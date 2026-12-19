"""Unit tests for calibration and selective prediction metrics on boundary cases."""

from __future__ import annotations

import numpy as np
import pytest

from bsce_calibration.metrics import (
    compute_accuracy,
    compute_auroc,
    compute_brier_score,
    compute_ece,
    compute_macro_f1,
    compute_nll,
    compute_risk_coverage,
    evaluate_predictions,
)


def test_perfect_predictions_boundary() -> None:
    """Perfect one-hot predictions yield optimal accuracy, calibration, and AURC."""
    probs = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    labels = np.array([0, 1, 2, 0, 1, 2])

    assert compute_accuracy(probs, labels) == pytest.approx(1.0)
    assert compute_auroc(probs, labels) == pytest.approx(1.0)
    assert compute_macro_f1(probs, labels) == pytest.approx(1.0)
    assert compute_nll(probs, labels) == pytest.approx(0.0, abs=1e-10)
    assert compute_brier_score(probs, labels) == pytest.approx(0.0, abs=1e-12)

    ece_res = compute_ece(probs, labels, n_bins=15)
    assert ece_res.ece == pytest.approx(0.0, abs=1e-12)
    assert ece_res.bin_counts.shape == (15,)
    assert int(ece_res.bin_counts.sum()) == len(labels)

    rc_res = compute_risk_coverage(probs, labels, target_coverages=(0.8, 0.9, 1.0))
    assert rc_res.aurc == pytest.approx(0.0, abs=1e-12)
    assert rc_res.risk_at_coverage[0.8] == pytest.approx(0.0)
    assert rc_res.risk_at_coverage[0.9] == pytest.approx(0.0)
    assert rc_res.risk_at_coverage[1.0] == pytest.approx(0.0)


def test_uniform_binary_predictions_boundary() -> None:
    """Uniform binary probabilities (0.5, 0.5) yield exact analytic metric values."""
    probs = np.full((10, 2), 0.5)
    labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

    assert compute_nll(probs, labels) == pytest.approx(np.log(2.0), rel=1e-6)
    assert compute_brier_score(probs, labels) == pytest.approx(0.5, rel=1e-6)

    # All samples predict class 0 (tie), which is correct 50% of the time at conf 0.5.
    ece_res = compute_ece(probs, labels, n_bins=15)
    assert ece_res.ece == pytest.approx(0.0, abs=1e-12)
    assert int(ece_res.bin_counts.sum()) == 10


def test_all_wrong_selective_risk_and_brier() -> None:
    """All-wrong confident predictions yield Brier=2.0 and AURC=1.0."""
    probs = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    labels = np.array([0, 1, 0, 1, 0])

    assert compute_accuracy(probs, labels) == pytest.approx(0.0)
    assert compute_brier_score(probs, labels) == pytest.approx(2.0)

    rc_res = compute_risk_coverage(probs, labels, target_coverages=(0.8, 0.9, 1.0))
    assert rc_res.aurc == pytest.approx(1.0)
    assert rc_res.risk_at_coverage[0.8] == pytest.approx(1.0)
    assert rc_res.risk_at_coverage[1.0] == pytest.approx(1.0)


def test_evaluate_predictions_structure() -> None:
    """evaluate_predictions returns expected keys and 15-bin count invariant."""
    logits = np.array([[2.0, -1.0], [-1.5, 2.5], [0.2, 0.1], [-0.4, 0.9]])
    labels = np.array([0, 1, 1, 1])
    out = evaluate_predictions(logits, labels, n_bins=15)

    for key in (
        "accuracy",
        "auroc",
        "macro_f1",
        "nll",
        "brier",
        "ece",
        "ece_details",
        "aurc",
        "risk_at_80",
        "risk_at_90",
        "risk_at_100",
    ):
        assert key in out
    assert len(out["ece_details"]["bin_counts"]) == 15
    assert sum(out["ece_details"]["bin_counts"]) == len(labels)
