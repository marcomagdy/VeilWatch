"""Reading frames, and turning a frame into what the model sees."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import cv2
import numpy as np

from .errors import UserError
from .task import InputConfig


def frames_at(path: Path, times: Iterable[float]) -> Iterator[tuple[float, np.ndarray]]:
    """The first frame at or after each time. Times must rise.

    Reads in order, by media time, the way veilwatch reads a file.
    """
    if not path.is_file():
        raise UserError(f"no video at {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise UserError(f"cannot open {path}")
        now = -1.0
        for t in times:
            if t <= now + 1e-6:
                continue  # the last frame already covers this time
            while cap.grab():
                now = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
                if now + 1e-6 >= t:
                    break
            else:
                return
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                return
            yield now, frame
    finally:
        cap.release()


def every(period: float) -> Iterator[float]:
    n = 0
    while True:
        yield n * period
        n += 1


def region_in(cfg: InputConfig, width: int, height: int) -> tuple[int, int, int, int]:
    """The region in a frame of this size: x, y, width, height.

    Recordings come in several resolutions, so it scales with the frame. Another shape
    means another view, and there the region would be wrong.
    """
    if not cfg.frame_size:
        return 0, 0, width, height
    fw, fh = cfg.frame_size
    if abs(width * fh - height * fw) > max(fw, fh):  # allows a pixel of rounding
        raise UserError(f"the frame is {width}x{height}, which is not the shape of {fw}x{fh} in task.toml")
    x, y, w, h = cfg.region or (0, 0, fw, fh)
    left, right = x * width // fw, (x + w) * width // fw
    top, bottom = y * height // fh, (y + h) * height // fh
    if right <= left or bottom <= top:
        raise UserError(f"the region is empty in a {width}x{height} frame")
    return left, top, right - left, bottom - top


def crop(frame: np.ndarray, cfg: InputConfig) -> np.ndarray:
    """The model input, still BGR and 0..255. The same steps must run wherever the model does."""
    h, w = frame.shape[:2]
    x, y, rw, rh = region_in(cfg, w, h)
    return cv2.resize(frame[y : y + rh, x : x + rw], (cfg.size, cfg.size), interpolation=cv2.INTER_AREA)
