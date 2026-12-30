"""Makes the small model and pictures that tests/smoke.ps1 uses. Everything is drawn.

The layers are the same kinds as the real "small" model, only narrower.
Run from the training folder: uv run python ../tests/make_model.py
"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from watchtrain.model import Normalize
from watchtrain.train import flat_pictures, to_tensor

OUT = Path(__file__).parent / "data" / "model"
REGION, FRAME, SIZE = (200, 40, 240, 280), (640, 360), 32
CLASSES = ["closed", "open", "other"]


def draw(kind: str, rng: np.random.Generator) -> np.ndarray:
    """A brown wall with a doorway. In it: a red veil with a gold cross, or a bright room."""
    dx, dy = (int(v) for v in rng.integers(-8, 9, 2))
    if kind == "other":
        frame = np.full((FRAME[1], FRAME[0], 3), (90, 60, 20), np.uint8)
        cv2.circle(frame, (320 + dx * 4, 180 + dy * 4), 70, (200, 170, 60), -1)
    else:
        frame = np.full((FRAME[1], FRAME[0], 3), (30, 50, 80), np.uint8)
        inside, mark = ((25, 20, 130), (60, 170, 200)) if kind == "closed" else ((225, 230, 235), (120, 90, 60))
        cv2.rectangle(frame, (230 + dx, 60 + dy), (410 + dx, 300 + dy), inside, -1)
        cv2.rectangle(frame, (310 + dx, 110 + dy), (330 + dx, 250 + dy), mark, -1)
        cv2.rectangle(frame, (270 + dx, 150 + dy), (370 + dx, 170 + dy), mark, -1)
    return np.clip(frame * rng.uniform(0.75, 1.2), 0, 255).astype(np.uint8)


def crop(frame: np.ndarray) -> np.ndarray:
    x, y, w, h = REGION
    return cv2.resize(frame[y : y + h, x : x + w], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def main() -> None:
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    labels = torch.arange(300) % 3
    images = to_tensor([crop(draw(CLASSES[i], rng)) for i in labels.tolist()])
    flat = flat_pictures(100, SIZE, torch.Generator().manual_seed(0))
    images, labels = torch.cat([images, flat]), torch.cat([labels, torch.full((100,), CLASSES.index("other"))])
    layers, channels = [], 3
    for out in (4, 8, 8):
        layers += [nn.Conv2d(channels, out, 3, 2, 1, bias=False), nn.BatchNorm2d(out), nn.ReLU()]
        channels = out
    net = nn.Sequential(Normalize(), *layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(channels, 3))
    optimizer = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(300):
        optimizer.zero_grad()
        nn.functional.cross_entropy(net(images), labels).backward()
        optimizer.step()

    OUT.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        nn.Sequential(net, nn.Softmax(1)).eval(),
        (torch.zeros(1, 3, SIZE, SIZE),),
        OUT / "model.onnx",
        opset_version=18,
        dynamo=True,
        external_data=False,
        verbose=False,
    )
    info = {
        "classes": CLASSES,
        "input": {"region": REGION, "frame_size": FRAME, "size": SIZE, "resize": "area", "color": "RGB"},
        "decide": {"threshold": 0.8},
    }
    (OUT / "model.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    for name in CLASSES:
        cv2.imwrite(str(OUT / f"{name}.png"), draw(name, np.random.default_rng(7)))
    cv2.imwrite(str(OUT / "flat.png"), np.full((FRAME[1], FRAME[0], 3), 128, np.uint8))


main()
