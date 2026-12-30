"""Training."""

from __future__ import annotations

import csv
import random
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .errors import UserError
from .extract import Sample
from .model import build, parameter_count
from .runs import write_json
from .task import AugmentConfig, Task


def to_tensor(images: list[np.ndarray]) -> torch.Tensor:
    """BGR bytes to RGB, 0..1, channels first."""
    batch = np.stack(images)[..., ::-1].transpose(0, 3, 1, 2)
    return torch.from_numpy(np.ascontiguousarray(batch)).float() / 255


def load_batch(samples: list[Sample]) -> tuple[torch.Tensor, torch.Tensor]:
    images = []
    for s in samples:
        image = cv2.imread(str(s.path), cv2.IMREAD_COLOR)
        if image is None:
            raise UserError(f"cannot read {s.path}. Delete its folder and extract again.")
        images.append(image)
    return to_tensor(images), torch.tensor([s.label for s in samples])


def augment(x: torch.Tensor, cfg: AugmentConfig, rng: torch.Generator) -> torch.Tensor:
    n, _, h, w = x.shape

    def spread(*shape: int) -> torch.Tensor:
        return torch.rand(*shape, generator=rng) * 2 - 1

    if cfg.shift or cfg.flip:
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0] = theta[:, 1, 1] = 1
        if cfg.flip:
            theta[:, 0, 0] = torch.where(torch.rand(n, generator=rng) < 0.5, -1.0, 1.0)
        theta[:, :, 2] = spread(n, 2) * cfg.shift * 2  # the grid runs -1..1
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)

    # People: blocks of plain color, or of another picture so they have texture.
    source = x.clone()
    x = x.clone()
    for i in range(n):
        for _ in range(int(torch.randint(cfg.blocks + 1, (1,), generator=rng))):
            r = torch.rand(8, generator=rng)
            bw, bh = (max(1, int(side * cfg.block_size * float(v))) for side, v in ((w, r[0]), (h, r[1])))
            left, top = int(r[2] * (w - bw + 1)), int(r[3] * (h - bh + 1))
            if r[4] < 0.5:
                x[i, :, top : top + bh, left : left + bw] = r[5:8].view(3, 1, 1)
            else:
                j = int(r[5] * n)
                sl, st = int(r[6] * (w - bw + 1)), int(r[7] * (h - bh + 1))
                x[i, :, top : top + bh, left : left + bw] = source[j, :, st : st + bh, sl : sl + bw]

    gain = (1 + spread(n, 1, 1, 1) * cfg.brightness) * (1 + spread(n, 3, 1, 1) * cfg.color)
    return (x * gain).clamp(0, 1)


def flat_pictures(n: int, size: int, rng: torch.Generator) -> torch.Tensor:
    """One flat color each, half of them gray, some with faint noise. A lost signal looks like this."""
    # Reaches past 0..1, so pure black and pure white come up often.
    color = (torch.rand(n, 3, 1, 1, generator=rng) * 1.2 - 0.1).clamp(0, 1)
    gray = torch.rand(n, 1, 1, 1, generator=rng) < 0.5
    color = torch.where(gray, color[:, :1], color)
    noise = torch.randn(n, 3, size, size, generator=rng) * torch.rand(n, 1, 1, 1, generator=rng) * 0.02
    return (color + noise).clamp(0, 1)


def pick_device(name: str) -> torch.device:
    if name != "auto":
        try:
            device = torch.device(name)
            torch.zeros(1, device=device)
        except (RuntimeError, AssertionError) as e:
            raise UserError(f"cannot use device {name!r}: {str(e).splitlines()[0]}") from None
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def predict_probs(model: nn.Module, samples: list[Sample], device: torch.device, batch: int = 128) -> torch.Tensor:
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(samples), batch):
            x, _ = load_batch(samples[i : i + batch])
            out.append(model(x.to(device)).softmax(1).cpu())
    return torch.cat(out)


def balanced(probs: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    """Loss and accuracy where each class counts the same, however many frames it has."""
    losses, hits = [], []
    for c in labels.unique():
        p = probs[labels == c]
        losses.append(-p[:, c].clamp_min(1e-7).log().mean())
        hits.append((p.argmax(1) == c).float().mean())
    return float(torch.stack(losses).mean()), float(torch.stack(hits).mean())


def _run_folder(task: Task) -> Path:
    name = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder, n = task.runs_dir / name, 2
    while folder.exists():
        folder, n = task.runs_dir / f"{name}-{n}", n + 1
    folder.mkdir(parents=True)
    return folder


def train(task: Task, samples: list[Sample], splits: dict[str, str], device_name: str = "auto", say=print) -> Path:
    cfg = task.train
    train_set = [s for s in samples if splits[s.group] == "train"]
    val_set = [s for s in samples if splits[s.group] == "val"]
    if not train_set or not val_set:
        raise UserError("training needs at least two labeled groups: one to train on, one to tune on")
    counts = Counter(s.label for s in train_set)
    if missing := [c for i, c in enumerate(task.classes) if not counts[i]]:
        raise UserError(f"no training frames for: {', '.join(missing)}. Label more, or edit {task.splits_path}")
    if unseen := [c for i, c in enumerate(task.classes) if not any(s.label == i for s in val_set)]:
        say(f"warning: the val split has no frames for: {', '.join(unseen)}")

    device = pick_device(device_name)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = torch.Generator().manual_seed(cfg.seed)
    model = build(cfg.arch, len(task.classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg.epochs)

    # Rare classes are drawn more often, so an epoch is balanced.
    weights = torch.tensor([1 / counts[s.label] for s in train_set], dtype=torch.double)
    val_labels = torch.tensor([s.label for s in val_set])
    flat_label = task.classes.index(task.augment.flat_class) if task.augment.flat_class else None
    if flat_label is not None:
        # The same ones every epoch, and none that training sees.
        val_flat = flat_pictures(100, task.input.size, torch.Generator().manual_seed(cfg.seed + 1))
        val_labels = torch.cat([val_labels, torch.full((len(val_flat),), flat_label)])
    say(
        f"{len(train_set)} training frames, {len(val_set)} tuning frames, "
        f"{parameter_count(model):,} parameters, on {device}"
    )
    if flat_label is not None:
        say(f"plus drawn flat-color pictures as {task.augment.flat_class}, in training and tuning")

    folder = _run_folder(task)
    best = best_epoch = None
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as f:
        history = csv.writer(f, lineterminator="\n")
        history.writerow(["epoch", "train_loss", "val_loss", "val_accuracy"])
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            order = torch.multinomial(weights, max(len(train_set), cfg.batch), replacement=True, generator=rng)
            total = seen = 0
            for idx in order.split(cfg.batch):
                if len(idx) < 2:
                    continue  # batch norm needs two
                x, y = load_batch([train_set[i] for i in idx.tolist()])
                x = augment(x, task.augment, rng)
                if flat_label is not None:
                    flat = flat_pictures(max(1, round(len(y) * task.augment.flat_share)), task.input.size, rng)
                    x, y = torch.cat([x, flat]), torch.cat([y, torch.full((len(flat),), flat_label)])
                x, y = x.to(device), y.to(device)
                loss = F.cross_entropy(model(x), y, label_smoothing=0.05)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(y)
                seen += len(y)
            schedule.step()

            probs = predict_probs(model, val_set, device)
            if flat_label is not None:
                with torch.inference_mode():
                    probs = torch.cat([probs, model(val_flat.to(device)).softmax(1).cpu()])
            val_loss, val_acc = balanced(probs, val_labels)
            history.writerow([epoch, f"{total / seen:.4f}", f"{val_loss:.4f}", f"{val_acc:.4f}"])
            f.flush()
            better = best is None or val_loss < best
            say(
                f"epoch {epoch:3d}  train loss {total / seen:.4f}  val loss {val_loss:.4f}  "
                f"val accuracy {val_acc:.3f}{'  *' if better else ''}"
            )
            if better:
                best, best_epoch = val_loss, epoch
                torch.save({k: v.cpu() for k, v in model.state_dict().items()}, folder / "weights.pt")
            elif epoch - best_epoch >= cfg.patience:
                say(f"no gain for {cfg.patience} epochs, stopping")
                break

    # Written last. A folder without it is an unfinished run.
    write_json(
        folder / "model.json",
        {
            "task": task.name,
            "classes": task.classes,
            "arch": cfg.arch,
            "input": {**asdict(task.input), "resize": "area", "color": "RGB", "range": [0, 1]},
            "decide": asdict(task.decide),
            "train": asdict(cfg),
            "augment": asdict(task.augment),
            "groups": {s: sorted(g for g, v in splits.items() if v == s) for s in ("train", "val", "test")},
            "best_epoch": best_epoch,
            "torch": torch.__version__,
        },
    )
    say(f"best epoch {best_epoch}, saved in {folder}")
    return folder
