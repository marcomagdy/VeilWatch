"""The command line."""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

from .errors import UserError
from .labels import VideoLabels, load_labels, parse_time
from .splits import SPLITS, load_splits
from .task import Task, init_task, load_task

# PyTorch takes seconds to load, so commands import it only when they need it.


def cmd_init(a) -> None:
    root = init_task(a.task, a.classes)
    print(f"made {root}. Next: put recordings in {root / 'videos'}, set the region in task.toml, fill in labels.csv")


def cmd_preview(a) -> None:
    import cv2

    from .video import crop, frames_at, region_in

    task = load_task(a.task)
    path = Path(a.video) if Path(a.video).is_file() else task.video_path(a.video)
    t, frame = next(frames_at(path, [a.at]), (None, None))
    if frame is None:
        raise UserError(f"{path} has no frame at {a.at:g} s")
    small = crop(frame, task.input)
    h, w = frame.shape[:2]
    if task.input.region:
        x, y, rw, rh = region_in(task.input, w, h)
        cv2.rectangle(frame, (x, y), (x + rw - 1, y + rh - 1), (0, 255, 0), 2)
    out = Path(a.out)
    small_out = out.with_name(f"{out.stem}-input{out.suffix}")
    try:
        ok = cv2.imwrite(str(out), frame) and cv2.imwrite(str(small_out), small)
    except cv2.error:
        ok = False
    if not ok:
        raise UserError(f"cannot write {out}. Use a name that ends in .png or .jpg")
    print(f"frame at {t:g} s is {w}x{h}\nwrote {out} (region in green) and {small_out} (what the model sees)")


def _summary(task: Task, videos: list[VideoLabels], splits: dict[str, str]) -> None:
    seconds: dict[tuple[str, str], float] = defaultdict(float)
    changes: dict[str, int] = defaultdict(int)
    tags = sorted({t for v in videos for s in v.segments for t in s.tags})
    for v in videos:
        split = splits[v.group]
        for s in v.segments:
            for name in {s.label, *(f"tag: {t}" for t in s.tags)}:
                seconds[split, name] += s.end - s.start
        changes[split] += sum(x.label != y.label for x, y in zip(v.segments, v.segments[1:]))
    rows = task.classes + [f"tag: {t}" for t in tags]
    width = max(len(r) for r in [*rows, "changes"]) + 2
    print("labeled minutes".ljust(width) + "".join(s.rjust(10) for s in SPLITS))
    for r in rows:
        print(r.ljust(width) + "".join(f"{seconds[s, r] / 60:.1f}".rjust(10) for s in SPLITS))
    print("changes".ljust(width) + "".join(str(changes[s]).rjust(10) for s in SPLITS))
    print("groups".ljust(width) + "".join(str(sum(v == s for v in splits.values())).rjust(10) for s in SPLITS))
    for s in SPLITS:
        if gone := [r for r in rows if not seconds[s, r]]:
            print(f"warning: {s} has no {', '.join(gone)}")


def _load(a) -> tuple[Task, list[VideoLabels], dict[str, str]]:
    task = load_task(a.task)
    videos = load_labels(task)
    return task, videos, load_splits(task, videos)


def cmd_check(a) -> None:
    task, videos, splits = _load(a)
    _summary(task, videos, splits)
    if missing := [v.video for v in videos if not task.video_path(v.video).is_file()]:
        raise UserError(f"no video file for: {', '.join(missing)}")


def cmd_extract(a) -> None:
    from .extract import extract

    task, videos, splits = _load(a)
    extract(task, videos)
    print()
    _summary(task, videos, splits)


def cmd_train(a) -> None:
    from .extract import load_samples
    from .train import train

    task, videos, splits = _load(a)
    # The test split stays closed here.
    videos = [v for v in videos if splits[v.group] != "test"]
    train(task, load_samples(task, videos), splits, a.device)


def cmd_eval(a) -> None:
    from .evaluate import evaluate
    from .extract import load_samples
    from .runs import load_run

    task, videos, splits = _load(a)
    run = load_run(task, a.run)
    if a.split == "test" and (before := sorted(task.runs_dir.glob("*/report-test.json"))):
        print(
            f"warning: the test split was already opened, for {', '.join(p.parent.name for p in before)}. "
            "Each time you choose by it, it says less.\n"
        )
    chosen = [v for v in videos if splits[v.group] == a.split]
    evaluate(task, run, videos, load_samples(task, chosen), splits, a.split, a.device)


def cmd_score(a) -> None:
    from .evaluate import print_score, read_trace
    from .events import changes_of, score

    task = load_task(a.task)
    video = next((v for v in load_labels(task) if v.video == a.video), None)
    if video is None:
        raise UserError(f"{a.video} has no labels")
    print_score(score(video, changes_of(read_trace(Path(a.trace), task.classes))))


def cmd_predict(a) -> None:
    import csv

    from .evaluate import watch, write_trace
    from .runs import load_run
    from .train import pick_device

    task = load_task(a.task)
    run = load_run(task, a.run)
    path = Path(a.video) if Path(a.video).is_file() else task.video_path(a.video)
    rows = list(watch(run, path, task.decide, pick_device(a.device)))
    if not rows:
        raise UserError(f"no frames in {path}")
    if a.trace:
        write_trace(Path(a.trace), run.classes, rows)

    # Answers that agree, in a row, become one label. Unsure moments are left out.
    segments: list[list] = []
    last = None
    for t, _, answer, _ in rows:
        if answer is not None and answer == last:
            segments[-1][1] = t
        elif answer is not None:
            segments.append([t, t, answer])
        last = answer
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["video", "start_sec", "end_sec", "label"])
    for start, end, label in segments:
        if end - start >= task.decide.hold(label) and end > start:
            out.writerow([path.name, f"{start:g}", f"{end:g}", label])


def cmd_export(a) -> None:
    from .export import export
    from .extract import load_samples
    from .runs import load_run

    task, videos, splits = _load(a)
    chosen = [v for v in videos if splits[v.group] != "test"]
    export(task, load_run(task, a.run), load_samples(task, chosen))


def _seconds(text: str) -> float:
    try:
        return parse_time(text)
    except ValueError:
        raise argparse.ArgumentTypeError("use seconds or H:MM:SS") from None


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="watchtrain", description="Train a small image classifier from time-labeled video.")
    sub = p.add_subparsers(required=True, metavar="COMMAND")

    def command(name: str, run, text: str, *options: str) -> argparse.ArgumentParser:
        c = sub.add_parser(name, help=text, description=text)
        c.set_defaults(func=run)
        c.add_argument("task", help="task folder")
        if "run" in options:
            c.add_argument("--run", help="name of a folder in runs/ (default: the newest)")
        if "device" in options:
            c.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
        return c

    c = command("init", cmd_init, "start a task folder")
    c.add_argument("classes", nargs="+", help="the possible answers, two or more")
    c = command("preview", cmd_preview, "save a frame with the region drawn on it, and the model's view")
    c.add_argument("video")
    c.add_argument("--at", type=_seconds, default=0.0, metavar="TIME")
    c.add_argument("--out", default="preview.png")
    command("check", cmd_check, "check the labels and show what each split holds")
    command("extract", cmd_extract, "save the labeled frames")
    command("train", cmd_train, "train a model", "device")
    c = command("eval", cmd_eval, "judge a model on videos it did not train on", "run", "device")
    c.add_argument("--split", choices=["val", "test"], default="val", help="open test once, at the end")
    c = command("score", cmd_score, "judge another detector by its trace file")
    c.add_argument("video", help="as named in the labels")
    c.add_argument("trace", help="CSV with t_sec and state columns")
    c = command("predict", cmd_predict, "run a model on a video and print draft labels", "run", "device")
    c.add_argument("video")
    c.add_argument("--trace", help="also write every sample to this CSV")
    command("export", cmd_export, "write model.onnx and check it in OpenCV", "run")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    try:
        a.func(a)
    except UserError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
