"""A run folder: one trained model, and what is needed to use it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from .errors import UserError
from .model import build
from .task import InputConfig, Task


@dataclass
class Run:
    folder: Path
    info: dict  # model.json
    model: nn.Module

    @property
    def classes(self) -> list[str]:
        return self.info["classes"]

    @property
    def input(self) -> InputConfig:
        i = self.info["input"]
        return InputConfig(i["region"], i["frame_size"], i["size"])


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_run(task: Task, name: str | None = None) -> Run:
    """The named run, or the newest."""
    if name:
        folder = task.runs_dir / name
    else:
        done = sorted(p.parent for p in task.runs_dir.glob("*/model.json"))
        if not done:
            raise UserError(f"no trained model yet. Run: watchtrain train {task.root}")
        folder = done[-1]
    if not (folder / "model.json").is_file():
        raise UserError(f"no model in {folder}")
    info = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    if info["classes"] != task.classes:
        raise UserError(f"{folder.name} was trained for other classes: {', '.join(info['classes'])}")
    model = build(info["arch"], len(info["classes"]), pretrained=False)
    model.load_state_dict(torch.load(folder / "weights.pt", map_location="cpu", weights_only=True))
    model.eval()
    return Run(folder, info, model)
