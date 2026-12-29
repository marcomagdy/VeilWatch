"""From noisy answers to a steady state, and how its changes compare with the labels."""

from __future__ import annotations

from dataclasses import dataclass, field

from .labels import VideoLabels
from .task import DecideConfig


class Tracker:
    """An answer must hold for its hold time before the state changes.

    None takes no side: it breaks every streak and the last state stands.
    The same rule as VeilTracker in src/detector.cpp, for any number of classes.
    """

    def __init__(self, cfg: DecideConfig) -> None:
        self.cfg = cfg
        self.state: str | None = None
        self._answer: str | None = None
        self._since = 0.0

    def update(self, t: float, answer: str | None) -> bool:
        """True when the state changes."""
        if answer != self._answer:
            self._answer, self._since = answer, t
        if answer is None or answer == self.state or t - self._since < self.cfg.hold(answer):
            return False
        self.state = answer
        return True


def answer(probs: list[float], classes: list[str], threshold: float) -> str | None:
    best = max(range(len(probs)), key=probs.__getitem__)
    return classes[best] if probs[best] >= threshold else None


@dataclass
class Change:
    time: float
    before: str | None
    after: str


def changes_of(states: list[tuple[float, str | None]]) -> list[Change]:
    out, last = [], None
    for t, s in states:
        if s is not None and s != last:
            out.append(Change(t, last, s))
            last = s
    return out


@dataclass
class Score:
    true_changes: int = 0
    delays: list[float] = field(default_factory=list)  # one per change found
    missed: list[str] = field(default_factory=list)
    false: list[str] = field(default_factory=list)
    unjudged: list[str] = field(default_factory=list)  # where nothing is labeled

    def add(self, other: Score) -> None:
        self.true_changes += other.true_changes
        for name in ("delays", "missed", "false", "unjudged"):
            getattr(self, name).extend(getattr(other, name))


def clock(t: float) -> str:
    s = int(t)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}"


def score(video: VideoLabels, changes: list[Change]) -> Score:
    """Matches each labeled change with the first detected change to the same class.

    It may come from the end of the old label (the seconds in between are the movement)
    to the end of the new one. The delay counts from the start of the new label, so it is
    negative when the change is caught halfway.
    """
    out = Score()
    used: set[int] = set()

    def note(t: float, before: str | None, after: str) -> str:
        return f"{video.video} {clock(t)} {before or 'start'} -> {after}"

    segs = video.segments
    for a, b in zip(segs, segs[1:]):
        if a.label == b.label:
            continue
        out.true_changes += 1
        for i, c in enumerate(changes):
            # The first state is a starting point, not a change that was seen.
            if i not in used and c.before is not None and c.after == b.label and a.end <= c.time < b.end:
                used.add(i)
                out.delays.append(c.time - b.start)
                break
        else:
            out.missed.append(note(b.start, a.label, b.label))
    for i, c in enumerate(changes):
        if i in used:
            continue
        seg = video.at(c.time)
        if seg is None:
            if c.before is not None:
                out.unjudged.append(note(c.time, c.before, c.after))
        elif seg.label != c.after:
            out.false.append(note(c.time, c.before, c.after))
        # Otherwise it returned to the right state. The wrong turn before it is counted.
    return out
