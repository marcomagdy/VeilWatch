"""splits.csv: which groups train, tune and test.

Neighboring frames are nearly the same picture, so whole groups are split, never frames.
A group keeps its split once assigned. That way a test group never slips into training
when more labels arrive. Edit the file to move groups by hand.
"""

from __future__ import annotations

import csv
import hashlib

from .errors import UserError
from .labels import VideoLabels
from .task import SplitConfig, Task

SPLITS = ("train", "val", "test")


def assign(groups: list[str], known: dict[str, str], cfg: SplitConfig) -> dict[str, str]:
    """Keeps known groups where they are and places the new ones."""
    share = {s: getattr(cfg, s) for s in SPLITS}
    wanted = [s for s in SPLITS if share[s] > 0]
    out = {g: known[g] for g in groups if g in known}
    new = [g for g in groups if g not in known]
    new.sort(key=lambda g: hashlib.sha256(f"{cfg.seed}:{g}".encode()).hexdigest())
    for g in new:
        count = {s: sum(v == s for v in out.values()) for s in SPLITS}
        # One in each first. After that, whichever is furthest below its share.
        empty = [s for s in wanted if count[s] == 0]
        out[g] = empty[0] if empty else max(wanted, key=lambda s: share[s] * len(groups) - count[s])
    return out


def _read(task: Task) -> dict[str, str]:
    path = task.splits_path
    if not path.is_file():
        return {}
    known: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            group, split = (row.get("group") or "").strip(), (row.get("split") or "").strip()
            if not group or split not in SPLITS:
                raise UserError(f"{path}: every row needs a group and a split: train, val or test")
            if group in known:
                raise UserError(f"{path}: {group} is listed twice")
            known[group] = split
    return known


def load_splits(task: Task, videos: list[VideoLabels]) -> dict[str, str]:
    """Group to split. Writes splits.csv when there are new groups."""
    known = _read(task)
    groups = list(dict.fromkeys(v.group for v in videos))
    splits = assign(groups, known, task.split)
    if any(g not in known for g in groups):
        # Keep rows whose labels are gone. They may come back.
        with task.splits_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["group", "split"])
            writer.writerows(sorted((known | splits).items()))
    return splits
