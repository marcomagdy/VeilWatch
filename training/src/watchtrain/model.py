"""The networks. Each takes RGB images, 0..1, and gives one raw score per class."""

from __future__ import annotations

import torch
from torch import nn

from .errors import UserError

ARCHS = ("small", "mobilenet_v3_small")


class Normalize(nn.Module):
    """Inside the network, so whoever runs the model cannot forget it."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


def _small(classes: int) -> nn.Module:
    layers: list[nn.Module] = []
    channels = 3
    for out in (16, 32, 64, 96, 128):
        layers += [
            nn.Conv2d(channels, out, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out),
            nn.ReLU(),
        ]
        channels = out
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(channels, classes))


class ClipSigmoid(nn.Module):
    """nn.Hardsigmoid, spelled out.

    OpenCV 5.1 gets the ONNX HardSigmoid operator wrong when its slope is 1/6, which is what
    PyTorch writes. Answers were off by up to 0.75. As plain arithmetic they agree.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x / 6 + 0.5).clamp(0, 1)


def _replace_hardsigmoid(net: nn.Module) -> None:
    for name, child in net.named_children():
        if isinstance(child, nn.Hardsigmoid):
            setattr(net, name, ClipSigmoid())
        else:
            _replace_hardsigmoid(child)


def _mobilenet(classes: int, pretrained: bool) -> nn.Module:
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    net = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, classes)
    _replace_hardsigmoid(net)
    return net


def build(arch: str, classes: int, pretrained: bool = True) -> nn.Module:
    if arch == "small":
        net = _small(classes)
    elif arch == "mobilenet_v3_small":
        net = _mobilenet(classes, pretrained)
    else:
        raise UserError(f"unknown arch {arch!r}. Choose from: {', '.join(ARCHS)}")
    return nn.Sequential(Normalize(), net)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
