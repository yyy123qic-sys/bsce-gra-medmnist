"""Classification, calibration, and selective prediction evaluation metrics."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score

ArrayLike = np.ndarray | torch.Tensor


def _to_numpy_float64(array: ArrayLike) -> np.ndarray:
    """Convert a NumPy array or PyTorch tensor to a float64 NumPy array."""
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy().astype(np.float64, copy=False)
    return np.asarray(array, dtype=np.float64)


def _to_numpy_int64(array: ArrayLike) -> np.ndarray:
    """Convert labels to a 1-D int64 NumPy array."""
    if isinstance(array, torch.Tensor):
        return array.detach().cpu().numpy().reshape(-1).astype(np.int64, copy=False)
    return np.asarray(array, dtype=np.int64).reshape(-1)


def logits_to_probs(logits: ArrayLike) -> np.ndarray:
    """Apply a numerically stable softmax to 2-D logits.

    Args:
        logits: Raw logit matrix of shape ``(N, C)``.

    Returns:
        Probability matrix of shape ``(N, C)`` with rows summing to 1.
    """
    z = _to_numpy_float64(logits)
    if z.ndim != 2:
        raise ValueError(f"Expected 2-D logits of shape (N, C), got {z.shape}.")
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def _validate_probs_and_labels(
    probs: ArrayLike,
    labels: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate shapes of probability matrix and 1-D integer labels."""
    p = _to_numpy_float64(probs)
    y = _to_numpy_int64(labels)
    if p.ndim != 2:
        raise ValueError(f"Expected 2-D probs of shape (N, C), got {p.shape}.")
    if p.shape[0] != y.shape[0]:
        raise ValueError(
            f"Sample count mismatch: probs has {p.shape[0]}, labels has {y.shape[0]}."
        )
    if p.shape[0] == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    return p, y


@dataclass
class ECEResult:
    """Output of Expected Calibration Error (ECE) computation.

    Attributes:
        ece: Weighted average absolute gap between bin accuracy and confidence.
        bin_edges: Equal-width bin boundaries of shape ``(n_bins + 1,)``.
        bin_counts: Sample counts per bin of shape ``(n_bins,)``.
        bin_accuracies: Mean accuracy per bin (0.0 for empty bins).
        bin_confidences: Mean confidence per bin (0.0 for empty bins).
    """

    ece: float
    bin_edges: np.ndarray
    bin_counts: np.ndarray
    bin_accuracies: np.ndarray
    bin_confidences: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        """Serialize ECE fields to JSON-safe Python lists and scalars."""
        return {
            "ece": float(self.ece),
            "bin_edges": self.bin_edges.tolist(),
            "bin_counts": [int(c) for c in self.bin_counts],
            "bin_accuracies": self.bin_accuracies.tolist(),
            "bin_confidences": self.bin_confidences.tolist(),
        }


@dataclass
class RiskCoverageResult:
    """Output of selective prediction Risk-Coverage evaluation.

    Attributes:
        coverages: Monotonically increasing coverage values ``k / N``.
        risks: Cumulative selective error rate at each coverage level.
        aurc: Area Under the Risk-Coverage curve (``mean(risks)``).
        risk_at_coverage: Mapping from target coverage (e.g. ``0.8``) to risk.
    """

    coverages: np.ndarray
    risks: np.ndarray
    aurc: float
    risk_at_coverage: dict[float, float]

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary scalars (without full arrays) for metrics JSON."""
        return {
            "aurc": float(self.aurc),
            "risk_at_coverage": {
                f"{int(round(cov * 100))}": float(val)
                for cov, val in self.risk_at_coverage.items()
            },
        }


def compute_accuracy(probs: ArrayLike, labels: ArrayLike) -> float:
    """Compute top-1 classification accuracy.

    Args:
        probs: Predicted probabilities of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.

    Returns:
        Accuracy in ``[0.0, 1.0]``.
    """
    p, y = _validate_probs_and_labels(probs, labels)
    preds = np.argmax(p, axis=1)
    return float(np.mean(preds == y))


def compute_auroc(probs: ArrayLike, labels: ArrayLike) -> float:
    """Compute AUROC for binary or multi-class classification.

    Uses ``probs[:, 1]`` for binary tasks and macro One-vs-Rest for multi-class
    tasks. Returns ``float("nan")`` if fewer than 2 distinct classes are present
    or if a class is missing in a multi-class evaluation split.

    Args:
        probs: Predicted probabilities of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.

    Returns:
        AUROC score in ``[0.0, 1.0]``, or ``nan`` when undefined.
    """
    p, y = _validate_probs_and_labels(probs, labels)
    num_classes = p.shape[1]
    unique_labels = np.unique(y)
    if unique_labels.size < 2:
        return float("nan")

    try:
        if num_classes == 2:
            return float(roc_auc_score(y, p[:, 1]))
        if unique_labels.size < num_classes:
            return float("nan")
        return float(roc_auc_score(y, p, multi_class="ovr", average="macro"))
    except ValueError:
        return float("nan")


def compute_macro_f1(probs: ArrayLike, labels: ArrayLike) -> float:
    """Compute macro-averaged F1 score across classes present in labels/preds.

    Args:
        probs: Predicted probabilities of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.

    Returns:
        Macro-F1 score in ``[0.0, 1.0]``.
    """
    p, y = _validate_probs_and_labels(probs, labels)
    preds = np.argmax(p, axis=1)
    return float(f1_score(y, preds, average="macro", zero_division=0))


def compute_nll(
    probs: ArrayLike,
    labels: ArrayLike,
    eps: float = 1e-12,
) -> float:
    """Compute mean Negative Log-Likelihood (cross-entropy).

    Args:
        probs: Predicted probabilities of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.
        eps: Clipping floor to avoid ``log(0)``.

    Returns:
        Non-negative scalar NLL.
    """
    p, y = _validate_probs_and_labels(probs, labels)
    p_true = np.clip(p[np.arange(p.shape[0]), y], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def compute_brier_score(probs: ArrayLike, labels: ArrayLike) -> float:
    """Compute mean multi-class Brier Score.

    Formula:
        ``Brier = (1 / N) * sum_i sum_k (p_{i,k} - y_{i,k})^2``.

    Args:
        probs: Predicted probabilities of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.

    Returns:
        Mean Brier Score in ``[0.0, 2.0]``.
    """
    p, y = _validate_probs_and_labels(probs, labels)
    one_hot = np.zeros_like(p)
    one_hot[np.arange(p.shape[0]), y] = 1.0
    return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))


def compute_ece(
    probs: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
) -> ECEResult:
    """Compute equal-width Expected Calibration Error (ECE) with per-bin counts.

    The first bin covers ``[0, 1 / n_bins]`` inclusively; subsequent bins cover
    ``(lower, upper]`` so that every confidence in ``[0, 1]`` belongs to exactly
    one bin and ``sum(bin_counts) == N``.

    Args:
        probs: Predicted probabilities of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.
        n_bins: Number of equal-width confidence bins.

    Returns:
        ``ECEResult`` containing scalar ECE, bin edges, counts, accuracies,
        and confidences.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    p, y = _validate_probs_and_labels(probs, labels)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_counts = np.zeros(n_bins, dtype=np.int64)
    bin_accuracies = np.zeros(n_bins, dtype=np.float64)
    bin_confidences = np.zeros(n_bins, dtype=np.float64)

    n_samples = p.shape[0]
    ece = 0.0
    for idx in range(n_bins):
        lower = bin_edges[idx]
        upper = bin_edges[idx + 1]
        if idx == 0:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences > lower) & (confidences <= upper)
        count = int(np.sum(in_bin))
        bin_counts[idx] = count
        if count > 0:
            acc = float(np.mean(accuracies[in_bin]))
            conf = float(np.mean(confidences[in_bin]))
            bin_accuracies[idx] = acc
            bin_confidences[idx] = conf
            ece += (count / n_samples) * abs(acc - conf)

    return ECEResult(
        ece=float(ece),
        bin_edges=bin_edges,
        bin_counts=bin_counts,
        bin_accuracies=bin_accuracies,
        bin_confidences=bin_confidences,
    )


def compute_risk_coverage(
    probs: ArrayLike,
    labels: ArrayLike,
    target_coverages: Sequence[float] = (0.8, 0.9, 1.0),
) -> RiskCoverageResult:
    """Compute the Risk-Coverage curve, AURC, and selective risks.

    Samples are ranked in descending order of maximum softmax confidence.
    For each prefix of length ``k`` (coverage ``k / N``), selective risk is
    the cumulative error rate over the ``k`` most confident predictions.

    Args:
        probs: Predicted probabilities of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.
        target_coverages: Coverage fractions in ``(0, 1]`` to report.

    Returns:
        ``RiskCoverageResult`` containing coverages, risks, AURC, and a mapping
        of requested coverage levels to selective risk.
    """
    p, y = _validate_probs_and_labels(probs, labels)
    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    errors = (predictions != y).astype(np.float64)

    order = np.argsort(-confidences, kind="mergesort")
    sorted_errors = errors[order]

    n_samples = p.shape[0]
    counts = np.arange(1, n_samples + 1, dtype=np.float64)
    coverages = counts / float(n_samples)
    risks = np.cumsum(sorted_errors) / counts
    aurc = float(np.mean(risks))

    risk_at_coverage: dict[float, float] = {}
    for cov in target_coverages:
        if not (0.0 < cov <= 1.0):
            raise ValueError(f"Coverage must lie in (0, 1], got {cov}.")
        k = max(1, min(n_samples, int(math.ceil(cov * n_samples))))
        risk_at_coverage[float(cov)] = float(risks[k - 1])

    return RiskCoverageResult(
        coverages=coverages,
        risks=risks,
        aurc=aurc,
        risk_at_coverage=risk_at_coverage,
    )


def evaluate_predictions(
    logits: ArrayLike,
    labels: ArrayLike,
    n_bins: int = 15,
    target_coverages: Sequence[float] = (0.8, 0.9, 1.0),
) -> dict[str, Any]:
    """Compute the full suite of accuracy, calibration, and selective risk metrics.

    Args:
        logits: Raw or temperature-scaled logits of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.
        n_bins: Number of bins for ECE.
        target_coverages: Coverage thresholds for selective risk reporting.

    Returns:
        JSON-serializable dictionary of scalar metrics and ECE bin details.
    """
    probs = logits_to_probs(logits)
    ece_result = compute_ece(probs, labels, n_bins=n_bins)
    rc_result = compute_risk_coverage(
        probs,
        labels,
        target_coverages=target_coverages,
    )
    risk_dict = {
        f"risk_at_{int(round(cov * 100))}": float(val)
        for cov, val in rc_result.risk_at_coverage.items()
    }
    return {
        "accuracy": compute_accuracy(probs, labels),
        "auroc": compute_auroc(probs, labels),
        "macro_f1": compute_macro_f1(probs, labels),
        "nll": compute_nll(probs, labels),
        "brier": compute_brier_score(probs, labels),
        "ece": ece_result.ece,
        "ece_details": ece_result.to_dict(),
        "aurc": rc_result.aurc,
        **risk_dict,
    }
