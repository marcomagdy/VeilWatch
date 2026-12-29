"""Saves the labeled frames of each video as small PNG files, ready to train on.

Labels are not stored with the frames. They come from labels.csv each time, so there is
one place to correct them.
"""

from __future__ import annotations

import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import quote

import cv2

from .errors import UserError
from .labels import VideoLabels
from .task import SampleConfig, Task
from .video import crop, frames_at


@dataclass(frozen=True)
class Sample:
    path: Path
    video: str
    group: str
    time: float
    label: int
    tags: tuple[str, ...]


def plan_times(video: VideoLabels, cfg: SampleConfig) -> list[float]:
    """When to take frames: every so often, and more often where it is hard."""
    segs = video.segments
    changes = [t for a, b in zip(segs, segs[1:]) if a.label != b.label for t in (a.end, b.start)]
    times: set[float] = set()

    def add(start: float, end: float, step: float) -> None:
        # Multiples of the step, so sparse and dense times line up.
        n = math.ceil(start / step - 1e-9)
        while n * step < end:
            times.add(round(n * step, 3))
            n += 1

    for s in segs:
        add(s.start, s.end, cfg.every_sec)
        if set(s.tags) & set(cfg.dense_tags):
            add(s.start, s.end, cfg.dense_every_sec)
        for c in changes:
            lo, hi = max(s.start, c - cfg.dense_window_sec), min(s.end, c + cfg.dense_window_sec)
            if lo < hi:
                add(lo, hi, cfg.dense_every_sec)
        if not any(s.start <= t < s.end for t in times):
            times.add(round(s.start, 3))  # too short for the grid
    return sorted(times)


def _folder(task: Task, video: str) -> Path:
    return task.frames_dir / quote(video, safe=" ")


def _key(task: Task, video: VideoLabels, times: list[float]) -> dict:
    path = task.video_path(video.video)
    if not path.is_file():
        raise UserError(f"no video at {path}")
    stat = path.stat()
    return {"input": asdict(task.input), "times": times, "bytes": stat.st_size, "mtime": stat.st_mtime}


def _index(folder: Path) -> dict:
    try:
        return json.loads((folder / "index.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def extract(task: Task, videos: list[VideoLabels], say=print) -> None:
    for v in videos:
        times = plan_times(v, task.sample)
        key = _key(task, v, times)
        folder = _folder(task, v.video)
        if _index(folder).get("key") == key:
            say(f"{v.video}: up to date")
            continue
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        frames = []
        for t, frame in frames_at(task.video_path(v.video), times):
            if v.at(t) is None:
                continue  # the next frame fell past the end of the label
            name = f"{round(t * 1000):09d}.png"
            if not cv2.imwrite(str(folder / name), crop(frame, task.input)):
                raise UserError(f"cannot write {folder / name}")
            frames.append([name, t])
        if not frames:
            raise UserError(f"{v.video}: no frames at the labeled times")
        # Written last, so a stopped run is not taken for a finished one.
        (folder / "index.json").write_text(json.dumps({"key": key, "frames": frames}), encoding="utf-8")
        say(f"{v.video}: {len(frames)} frames")
        last = v.segments[-1].end
        if last - frames[-1][1] > 2 * task.sample.every_sec:
            say(f"  warning: labels run to {last:g} s, but the last frame is at {frames[-1][1]:g} s")


def load_samples(task: Task, videos: list[VideoLabels]) -> list[Sample]:
    out = []
    for v in videos:
        folder = _folder(task, v.video)
        index = _index(folder)
        if index.get("key") != _key(task, v, plan_times(v, task.sample)):
            raise UserError(f"{v.video}: frames are missing or out of date. Run: watchtrain extract {task.root}")
        for name, t in index["frames"]:
            seg = v.at(t)
            if seg:
                out.append(Sample(folder / name, v.video, v.group, t, task.classes.index(seg.label), seg.tags))
    return out
