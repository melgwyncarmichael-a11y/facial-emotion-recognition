"""The four networks, and the one way a picture is prepared for them."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models as tv


@dataclass(frozen=True)
class ModelSpec:
    label: str
    note: str
    size: int
    channels: int
    build: Callable[..., nn.Module]
    # Pretrained models only: the part that is fine-tuned after the new top layer.
    last_block: Callable[[nn.Module], nn.Module] | None = None


def _conv(inputs, outputs):
    return [nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.ReLU()]


def _simple_cnn(pretrained=False):
    return nn.Sequential(
        nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(64 * 12 * 12, 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 4),
    )


def _deeper_cnn(pretrained=False):
    layers, inputs = [], 1
    for outputs in (64, 128, 256, 256):
        layers += [*_conv(inputs, outputs), *_conv(outputs, outputs), nn.MaxPool2d(2), nn.Dropout2d(0.15)]
        inputs = outputs
    return nn.Sequential(
        *layers, nn.Flatten(), nn.Linear(256 * 3 * 3, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 4)
    )


def _vgg16(pretrained=True):
    m = tv.vgg16(weights=tv.VGG16_Weights.IMAGENET1K_V1 if pretrained else None)
    m.avgpool = nn.AdaptiveAvgPool2d(1)
    m.classifier = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.5), nn.Linear(256, 4))
    return m


def _efficientnet(pretrained=True):
    m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
    m.classifier = nn.Sequential(nn.Dropout(0.4), nn.Linear(1280, 4))
    return m


MODELS = {
    "simple_cnn": ModelSpec(
        "Simple CNN", "The starting point that every other model has to beat. Two small layers of filters, built from scratch.",
        48, 1, _simple_cnn),
    "deeper_cnn": ModelSpec(
        "Deeper CNN", "Built from scratch on small grey images, with eight layers of filters.",
        48, 1, _deeper_cnn),
    "vgg16": ModelSpec(
        "VGG16, pretrained", "First trained on large colour photos. The grey images are enlarged and copied into three colour channels.",
        96, 3, _vgg16, lambda m: m.features[24:]),
    "efficientnet": ModelSpec(
        "EfficientNet, pretrained", "A newer, smaller network, also first trained on large colour photos.",
        96, 3, _efficientnet, lambda m: m.features[6:]),
}


NATIVE = 48  # the dataset's own picture size


def to_grey(img, size):
    """Shrink to the dataset's size first, so a sharp photo looks like a training image."""
    small = img.convert("L").resize((NATIVE, NATIVE), Image.BILINEAR)
    return np.asarray(small.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def normalise(grey, spec):
    """Grey pictures from 0 to 1, shaped (n, size, size), to what the network expects."""
    x = grey[:, None]
    if spec.channels == 1:
        return (x - 0.5) / 0.25
    mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
    return (x.expand(-1, 3, -1, -1) - mean) / std


def preprocess(img, spec):
    grey = torch.from_numpy(to_grey(img, spec.size).copy()).float() / 255
    return normalise(grey[None], spec)[0]
