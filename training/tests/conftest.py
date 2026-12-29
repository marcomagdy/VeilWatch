import cv2
import numpy as np
import pytest

from watchtrain.task import init_task

COLORS = {"red": (30, 20, 180), "amber": (20, 150, 220), "green": (60, 160, 30)}
FPS = 5


def draw_video(path, segments, seed):
    """Plain colors with noise, changing light, and a gray figure that walks across."""
    rng = np.random.default_rng(seed)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (160, 120))
    assert out.isOpened()
    for i in range(int(segments[-1][1] * FPS)):
        t = i / FPS
        color = next(c for start, end, c in segments if t < end)
        frame = np.full((120, 160, 3), 90, np.float32)
        frame[20:100, 40:120] = COLORS[color]
        x = int(t * 12 + seed * 30) % 220 - 30
        cv2.rectangle(frame, (x, 30), (x + 24, 119), (110, 105, 100), -1)
        frame = frame * (1 + 0.15 * np.sin(t / 9 + seed)) + rng.normal(0, 6, frame.shape)
        out.write(frame.clip(0, 255).astype(np.uint8))
    out.release()


@pytest.fixture
def make_task(tmp_path):
    """A task folder with the given labels, and no videos."""

    def make(rows="", classes=("red", "amber", "green"), extra=""):
        root = init_task(tmp_path / "lights", list(classes))
        (root / "labels.csv").write_text("video,start_sec,end_sec,label,group,tags\n" + rows)
        if extra:
            (root / "task.toml").write_text(f"classes = {list(classes)}\n{extra}")
        return root

    return make
