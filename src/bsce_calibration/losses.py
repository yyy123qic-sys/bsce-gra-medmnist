"""Loss functions for model calibration, including CE, Focal, and BSCE-GRA.

Reference:
    Jinxu Lin et al., "Uncertainty Weighted Gradients for Model Calibration",
    CVPR 2025. Official repository: https://github.com/Jinxu-Lin/BSCE-GRA
    (see ``Losses/brier_score.py``: ``BSCELossGra`` and ``BSCELoss``).

    Focal Loss reference:
    T.-Y. Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

VALID_REDUCTIONS = frozenset({"mean", "sum", "none"})


def _reduce_loss(loss: torch.Tensor, reduction: str) -> torch.Tensor:
    """Reduce a per-sample loss tensor according to ``reduction``."""
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss


def _validate_inputs(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Validate shapes and return 1-D ``torch.long`` class target indices."""
    if logits.ndim != 2:
        raise ValueError(
            f"Expected 2-D logits of shape (batch, num_classes), got {logits.shape}."
        )
    targets = targets.view(-1).long()
    if targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Batch size mismatch: logits has {logits.shape[0]} rows, "
            f"targets has {targets.shape[0]} elements."
        )
    return targets


class CELoss(nn.Module):
    """Standard multi-class Cross-Entropy loss wrapper.

    Formula:
        ``L_CE(z, y) = -log softmax(z)_y``.

    Args:
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        if reduction not in VALID_REDUCTIONS:
            raise ValueError(f"Unsupported reduction '{reduction}'.")
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute cross-entropy loss.

        Args:
            logits: Raw model logits of shape ``(N, C)``.
            targets: Ground-truth class indices of shape ``(N,)`` or ``(N, 1)``.

        Returns:
            Scalar loss tensor (or shape ``(N,)`` if ``reduction="none"``).
        """
        targets = _validate_inputs(logits, targets)
        return F.cross_entropy(logits, targets, reduction=self.reduction)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss (Lin et al., ICCV 2017).

    Formula:
        ``L_FL(z, y) = -(1 - p_y)^gamma * log(p_y)``,
        where ``p = softmax(z)``.

    Args:
        gamma: Focusing exponent controlling down-weighting of easy examples.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).
    """

    def __init__(self, gamma: float = 3.0, reduction: str = "mean") -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0.0, got {gamma}.")
        if reduction not in VALID_REDUCTIONS:
            raise ValueError(f"Unsupported reduction '{reduction}'.")
        self.gamma = float(gamma)
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute multi-class focal loss.

        Args:
            logits: Raw model logits of shape ``(N, C)``.
            targets: Ground-truth class indices of shape ``(N,)`` or ``(N, 1)``.

        Returns:
            Scalar loss tensor (or shape ``(N,)`` if ``reduction="none"``).
        """
        targets = _validate_inputs(logits, targets)
        log_probs = F.log_softmax(logits, dim=-1)
        log_pt = log_probs.gather(dim=1, index=targets.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        weight = (1.0 - pt).clamp_min(0.0).pow(self.gamma)
        loss = -weight * log_pt
        return _reduce_loss(loss, self.reduction)


class BSCEGRALoss(nn.Module):
    """Brier Score Cross-Entropy with Gradient-Weighted Calibration (BSCE-GRA).

    Reference:
        Jinxu Lin et al., "Uncertainty Weighted Gradients for Model Calibration",
        CVPR 2025. Official repository: https://github.com/Jinxu-Lin/BSCE-GRA
        (``Losses/brier_score.py``, classes ``BSCELossGra`` and ``BSCELoss``).

    Formula:
        Given softmax probabilities ``p = softmax(z)`` and one-hot labels ``y``:
            ``u_gBS(p, y) = ||y - p||_r^gamma = (sum_k |y_k - p_k|^r)^(gamma / r)``
            ``L_BSCE-GRA(z, y) = sg(u_gBS(p, y)) * L_CE(z, y)``

        where ``sg(.)`` denotes stop-gradient (``.detach()``). Setting
        ``detach_weight=True`` yields the CVPR 2025 gradient-weighted update
        ``grad L = u_gBS(p, y) * grad L_CE``. Setting ``detach_weight=False``
        disables stop-gradient for ablation experiments (corresponding to
        ``BSCELoss`` in the official repository).

    Note:
        Instead of ``torch.norm``, the generalized Brier weight is computed as
        ``(|y - p|^r).sum(-1).clamp_min(eps)^(gamma / r)`` so that gradients
        remain finite (no ``0/0`` NaN) when ``detach_weight=False`` and a
        prediction approaches one-hot exactness.

    Args:
        gamma: Uncertainty-weight exponent (``gamma=0`` reduces to standard CE).
        norm: Lp norm order ``r`` (``r=2`` is Euclidean / Brier-style L2 norm).
        detach_weight: Whether to apply stop-gradient (``.detach()``) to the
            generalized Brier uncertainty weight.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).
        eps: Small positive floor for numerical stability when ``detach_weight=False``.
    """

    def __init__(
        self,
        gamma: float = 3.0,
        norm: float = 2.0,
        detach_weight: bool = True,
        reduction: str = "mean",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0.0, got {gamma}.")
        if norm <= 0.0:
            raise ValueError(f"norm must be > 0.0, got {norm}.")
        if reduction not in VALID_REDUCTIONS:
            raise ValueError(f"Unsupported reduction '{reduction}'.")
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0.0, got {eps}.")

        self.gamma = float(gamma)
        self.norm = float(norm)
        self.detach_weight = bool(detach_weight)
        self.reduction = reduction
        self.eps = float(eps)

    def compute_weight(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute the generalized Brier uncertainty weight ``u_gBS(p, y)``.

        Args:
            logits: Raw model logits of shape ``(N, C)``.
            targets: Ground-truth class indices of shape ``(N,)`` or ``(N, 1)``.

        Returns:
            Per-sample uncertainty weight tensor of shape ``(N,)``.
        """
        targets = _validate_inputs(logits, targets)
        if self.gamma == 0.0:
            return torch.ones(logits.shape[0], device=logits.device, dtype=logits.dtype)

        probs = F.softmax(logits, dim=-1)
        one_hot = F.one_hot(targets, num_classes=logits.shape[-1]).to(dtype=probs.dtype)
        # Avoid torch.norm backward NaN at exact zero when detach_weight=False.
        abs_diff_pow = (one_hot - probs).abs().pow(self.norm)
        norm_pow = abs_diff_pow.sum(dim=-1).clamp_min(self.eps)
        weight = norm_pow.pow(self.gamma / self.norm)
        if self.detach_weight:
            weight = weight.detach()
        return weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute BSCE-GRA (or non-detached BSCE ablation) loss.

        Args:
            logits: Raw model logits of shape ``(N, C)``.
            targets: Ground-truth class indices of shape ``(N,)`` or ``(N, 1)``.

        Returns:
            Scalar loss tensor (or shape ``(N,)`` if ``reduction="none"``).
        """
        targets = _validate_inputs(logits, targets)
        ce_loss = F.cross_entropy(logits, targets, reduction="none")
        weight = self.compute_weight(logits, targets)
        loss = weight * ce_loss
        return _reduce_loss(loss, self.reduction)


def build_loss(
    name: str,
    gamma: float = 3.0,
    norm: float = 2.0,
    reduction: str = "mean",
) -> nn.Module:
    """Instantiate a loss module by canonical experiment name.

    Args:
        name: One of ``"ce"``, ``"focal"``, ``"bsce_gra"``, or ``"bsce_no_detach"``.
        gamma: Focusing / uncertainty exponent for Focal and BSCE losses.
        norm: Lp norm order for BSCE losses.
        reduction: Reduction mode (``"mean"``, ``"sum"``, or ``"none"``).

    Returns:
        Configured ``nn.Module`` loss function.

    Raises:
        ValueError: If ``name`` is not recognized.
    """
    key = name.lower()
    if key == "ce":
        return CELoss(reduction=reduction)
    if key == "focal":
        return FocalLoss(gamma=gamma, reduction=reduction)
    if key == "bsce_gra":
        return BSCEGRALoss(
            gamma=gamma,
            norm=norm,
            detach_weight=True,
            reduction=reduction,
        )
    if key == "bsce_no_detach":
        return BSCEGRALoss(
            gamma=gamma,
            norm=norm,
            detach_weight=False,
            reduction=reduction,
        )
    raise ValueError(
        f"Unknown loss '{name}'. "
        "Expected one of: 'ce', 'focal', 'bsce_gra', 'bsce_no_detach'."
    )
