"""Model definitions adapted for MedMNIST medical image classification."""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
from torchvision.models import resnet18

from bsce_calibration.config import ModelConfig

logger = logging.getLogger(__name__)


class MedMNISTResNet18(nn.Module):
    """ResNet-18 classifier adapted to MedMNIST channel counts and resolution.

    Args:
        in_channels: Number of input channels (1 for PneumoniaMNIST, 3 for DermaMNIST).
        num_classes: Number of target output classes.
        small_inputs: If ``True``, replaces the 7x7 stride-2 stem and initial
            max-pool with a 3x3 stride-1 convolution and identity pool suited
            for 32x32 / 64x64 medical images.
    """

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        small_inputs: bool = True,
    ) -> None:
        super().__init__()
        if in_channels < 1:
            raise ValueError(f"in_channels must be >= 1, got {in_channels}.")
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        backbone = resnet18(weights=None)
        if small_inputs:
            backbone.conv1 = nn.Conv2d(
                in_channels,
                64,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False,
            )
            backbone.maxpool = nn.Identity()
        elif in_channels != 3:
            backbone.conv1 = nn.Conv2d(
                in_channels,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            )

        in_features = backbone.fc.in_features
        backbone.fc = nn.Linear(in_features, num_classes)
        self.backbone = backbone
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.small_inputs = small_inputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute unnormalized class logits for an input image batch.

        Args:
            x: Input image tensor of shape ``(N, C, H, W)``.

        Returns:
            Logit tensor of shape ``(N, num_classes)``.
        """
        return self.backbone(x)


def count_parameters(model: nn.Module) -> dict[str, int]:
    """Count total and trainable parameters of a PyTorch module.

    Args:
        model: PyTorch model instance.

    Returns:
        Dictionary with keys ``"total"`` and ``"trainable"``.
    """
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(
        param.numel() for param in model.parameters() if param.requires_grad
    )
    return {"total": int(total), "trainable": int(trainable)}


def build_model(
    config: ModelConfig,
    in_channels: int,
    num_classes: int,
) -> nn.Module:
    """Build a classification model from configuration.

    Args:
        config: Model configuration object.
        in_channels: Input image channel count.
        num_classes: Number of output classes.

    Returns:
        Initialized PyTorch model.

    Raises:
        ValueError: If ``config.arch`` is unsupported.
    """
    if config.arch.lower() != "resnet18":
        raise ValueError(f"Unsupported architecture: '{config.arch}'.")

    model = MedMNISTResNet18(
        in_channels=in_channels,
        num_classes=num_classes,
        small_inputs=config.small_inputs,
    )
    stats = count_parameters(model)
    logger.info(
        "Built %s (in_channels=%d, num_classes=%d, small_inputs=%s, "
        "params_total=%d, params_trainable=%d).",
        config.arch,
        in_channels,
        num_classes,
        config.small_inputs,
        stats["total"],
        stats["trainable"],
    )
    return model
