"""Writes model.onnx and checks that OpenCV gives the same answers as PyTorch."""

from __future__ import annotations

import warnings
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from .errors import UserError
from .extract import Sample
from .runs import Run, write_json
from .task import Task
from .train import to_tensor

CHECKS = 100
TOLERANCE = 1e-3


def compare(onnx_path: Path, model: nn.Module, images: list[np.ndarray]) -> float:
    """The largest difference in any probability."""
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    worst = 0.0
    for image in images:
        # What a C++ caller does: blobFromImage(crop, 1/255, size, 0, swapRB = true)
        net.setInput(cv2.dnn.blobFromImage(image, 1 / 255, swapRB=True))
        theirs = net.forward().reshape(-1)
        with torch.inference_mode():
            ours = model(to_tensor([image])).numpy().reshape(-1)
        if theirs.shape != ours.shape or not np.isfinite(theirs).all():
            raise UserError("OpenCV gave an answer of the wrong shape, or not a number")
        worst = max(worst, float(np.abs(theirs - ours).max()))
    return worst


def export(task: Task, run: Run, samples: list[Sample], say=print) -> Path:
    if run.input != task.input:
        raise UserError(f"[input] changed since {run.folder.name} was trained. Train again.")
    model = nn.Sequential(run.model.cpu(), nn.Softmax(dim=1)).eval()
    size = run.input.size
    draft = run.folder / "model.draft.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            model,
            (torch.zeros(1, 3, size, size),),
            draft,
            input_names=["image"],
            output_names=["probabilities"],
            opset_version=18,
            dynamo=True,
            external_data=False,
            verbose=False,
        )

    # Spread over all videos and classes, not the first hundred of one.
    step = max(1, len(samples) // CHECKS)
    images = [cv2.imread(str(s.path), cv2.IMREAD_COLOR) for s in samples[::step][:CHECKS]]
    if not images or any(i is None for i in images):
        raise UserError("no readable frames to check the export with. Extract them again.")
    worst = compare(draft, model, images)
    if worst > TOLERANCE:
        raise UserError(f"OpenCV and PyTorch differ by {worst:.4f}. Kept {draft} to look into, wrote no model.onnx")
    path = run.folder / "model.onnx"
    draft.replace(path)
    run.info["decide"] = asdict(task.decide)  # may have been tuned since training
    run.info["export_check"] = {"frames": len(images), "largest_difference": worst, "opencv": cv2.__version__}
    write_json(run.folder / "model.json", run.info)
    say(f"OpenCV {cv2.__version__} agrees with PyTorch on {len(images)} frames (largest difference {worst:.1e})")
    say(f"wrote {path} and {run.folder / 'model.json'}. Keep the two together.")
    return path
