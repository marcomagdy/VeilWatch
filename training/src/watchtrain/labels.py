"""labels.csv: which answer is right, from when to when, in which video."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from .errors import UserError
from .task import Task

REQUIRED = ["video", "start_sec", "end_sec", "label"]
OPTIONAL = ["group", "tags"]


@dataclass(frozen=True)
class Segment:
    start: float
    end: float  # not included
    label: str
    tags: tuple[str, ...] = ()


@dataclass
class VideoLabels:
    video: str
    group: str  # videos of one session share a group, and always a split
    segments: list[Segment] = field(default_factory=list)

    def at(self, t: float) -> Segment | None:
        return next((s for s in self.segments if s.start <= t < s.end), None)


def parse_time(text: str) -> float:
    """Seconds, or M:SS, or H:MM:SS."""
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(text)
    values = [float(p) for p in parts]
    if any(not 0 <= v < float("inf") for v in values) or any(v >= 60 for v in values[1:]):
        raise ValueError(text)
    total = 0.0
    for v in values:
        total = total * 60 + v
    return total


def load_labels(task: Task) -> list[VideoLabels]:
    path: Path = task.labels_path
    if not path.is_file():
        raise UserError(f"no labels at {path}")
    videos: dict[str, VideoLabels] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        if missing := [c for c in REQUIRED if c not in header]:
            raise UserError(f"{path}: missing column: {', '.join(missing)}")
        if unknown := [c for c in header if c not in REQUIRED + OPTIONAL]:
            raise UserError(f"{path}: unknown column: {', '.join(unknown)}")
        for row in reader:
            where = f"{path}:{reader.line_num}"
            if None in row:
                raise UserError(f"{where}: too many values")
            row = {k: (v or "").strip() for k, v in row.items()}
            if not any(row.values()):
                continue
            try:
                start, end = parse_time(row["start_sec"]), parse_time(row["end_sec"])
            except ValueError:
                raise UserError(f"{where}: times must be seconds or H:MM:SS") from None
            if end <= start:
                raise UserError(f"{where}: the end must be after the start")
            if row["label"] not in task.classes:
                raise UserError(f"{where}: unknown label {row['label']!r}. Classes: {', '.join(task.classes)}")
            if not row["video"]:
                raise UserError(f"{where}: no video name")
            group = row.get("group") or row["video"]
            entry = videos.setdefault(row["video"], VideoLabels(row["video"], group))
            if entry.group != group:
                raise UserError(f"{where}: {entry.video} is in two groups: {entry.group} and {group}")
            tags = tuple(row.get("tags", "").replace(";", " ").split())
            entry.segments.append(Segment(start, end, row["label"], tags))
    if not videos:
        raise UserError(f"{path} has no labels yet")
    for v in videos.values():
        v.segments.sort(key=lambda s: s.start)
        for a, b in zip(v.segments, v.segments[1:]):
            if b.start < a.end:
                raise UserError(f"{path}: {v.video} has overlapping labels at {b.start:g} s")
    return list(videos.values())
