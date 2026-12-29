"""Runs a model over whole videos and judges it by its changes, not only by frame."""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch

from .errors import UserError
from .events import Score, Tracker, answer, changes_of, score
from .extract import Sample
from .labels import VideoLabels
from .runs import Run, write_json
from .task import DecideConfig, Task
from .train import pick_device, predict_probs, to_tensor
from .video import crop, every, frames_at

Row = tuple[float, list[float], str | None, str | None]  # time, probabilities, answer, state


def watch(run: Run, path: Path, cfg: DecideConfig, device: torch.device) -> Iterator[Row]:
    """The model over a whole video, at the rate it would run live."""
    model = run.model.to(device)
    tracker = Tracker(cfg)
    frames = ((t, crop(f, run.input)) for t, f in frames_at(path, every(1 / cfg.sample_fps)))
    while batch := list(islice(frames, 64)):
        with torch.inference_mode():
            probs = model(to_tensor([f for _, f in batch]).to(device)).softmax(1).cpu().tolist()
        for (t, _), p in zip(batch, probs):
            a = answer(p, run.classes, cfg.threshold)
            tracker.update(t, a)
            yield t, p, a, tracker.state


def write_trace(path: Path, classes: list[str], rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["t_sec", "answer", "state", *(f"p_{c}" for c in classes)])
        for t, p, a, s in rows:
            w.writerow([f"{t:.3f}", a or "UNKNOWN", s or "UNKNOWN", *(f"{v:.4f}" for v in p)])


def read_trace(path: Path, classes: list[str]) -> list[tuple[float, str | None]]:
    """The states in a trace: ours, or one from `veilwatch run --trace`. Case does not matter."""
    names: dict[str, str | None] = {c.lower(): c for c in classes} | {"unknown": None}
    out = []
    try:
        with path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                out.append((float(row["t_sec"]), names[row["state"].strip().lower()]))
    except OSError as e:
        raise UserError(f"cannot read {path}: {e.strerror}") from None
    except (KeyError, ValueError, TypeError, AttributeError) as e:
        raise UserError(f"{path}: needs t_sec and state columns, with states {', '.join(classes)} ({e})") from None
    return out


def frame_report(classes: list[str], samples: list[Sample], probs: torch.Tensor) -> dict:
    n = len(classes)
    matrix = [[0] * n for _ in range(n)]
    by_tag: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for s, guess in zip(samples, probs.argmax(1).tolist()):
        matrix[s.label][guess] += 1
        for tag in set(s.tags) or {"(no tag)"}:
            by_tag[tag][0] += guess == s.label
            by_tag[tag][1] += 1
    return {
        "confusion": matrix,  # rows are the labels, columns the answers
        "recall": {c: matrix[i][i] / sum(matrix[i]) if sum(matrix[i]) else None for i, c in enumerate(classes)},
        "tags": {t: {"right": r, "frames": k} for t, (r, k) in sorted(by_tag.items())},
    }


def print_score(s: Score, say=print) -> None:
    say(f"changes: {len(s.delays)} of {s.true_changes} found, {len(s.missed)} missed, {len(s.false)} false")
    if s.delays:
        say(f"delay: {sum(s.delays) / len(s.delays):.1f} s on average, {max(s.delays):.1f} s at worst")
    for title, notes in (("missed", s.missed), ("false", s.false), ("not labeled there", s.unjudged)):
        for n in notes:
            say(f"  {title}: {n}")


def evaluate(
    task: Task,
    run: Run,
    videos: list[VideoLabels],
    samples: list[Sample],
    splits: dict[str, str],
    split: str,
    device_name: str = "auto",
    say=print,
) -> dict:
    chosen = [v for v in videos if splits[v.group] == split]
    if not chosen:
        raise UserError(f"no labeled videos in the {split} split")
    if run.input != task.input:
        raise UserError(f"[input] changed since {run.folder.name} was trained. Train again.")
    seen = run.info["groups"]["train"] + (run.info["groups"]["val"] if split == "test" else [])
    if leaked := sorted({v.group for v in chosen} & set(seen)):
        raise UserError(f"{run.folder.name} was trained or tuned on: {', '.join(leaked)}. The score would flatter it.")

    device = pick_device(device_name)
    groups = {v.group for v in chosen}
    picked = [s for s in samples if s.group in groups]
    report = {"split": split, "decide": asdict(task.decide)}
    report["frames"] = frame_report(task.classes, picked, predict_probs(run.model.to(device), picked, device))

    say(f"{run.folder.name} on {split}: {len(chosen)} videos, {len(picked)} frames\n")
    say("frames (rows are labels, columns are answers)")
    width = max(8, *(len(c) for c in task.classes)) + 2
    say(" " * width + "".join(c.rjust(width) for c in task.classes) + "  right".rjust(width))
    for c, row in zip(task.classes, report["frames"]["confusion"]):
        r = report["frames"]["recall"][c]
        say(c.ljust(width) + "".join(str(v).rjust(width) for v in row) + ("-" if r is None else f"{r:.1%}").rjust(width))
    for tag, v in report["frames"]["tags"].items():
        say(f"{tag}: {v['right']} of {v['frames']} right")

    total = Score()
    for v in chosen:
        rows = list(watch(run, task.video_path(v.video), task.decide, device))
        write_trace(run.folder / "traces" / f"{v.video}.csv", run.classes, rows)
        total.add(score(v, changes_of([(t, s) for t, _, _, s in rows])))
    say("")
    print_score(total, say)
    report["changes"] = asdict(total)
    write_json(run.folder / f"report-{split}.json", report)
    return report
