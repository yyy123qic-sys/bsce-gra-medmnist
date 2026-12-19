"""End-to-end 1-epoch synthetic smoke test covering training, TS, eval, and plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from bsce_calibration.config import load_config
from bsce_calibration.trainer import run_training

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_end_to_end_smoke_and_summarize(tmp_path: Path) -> None:
    """Run 1-epoch synthetic training, temperature scaling, eval, and plotting."""
    config = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    raw_dir = tmp_path / "raw"
    run_dir = raw_dir / config.dataset.name / config.loss.name / f"seed_{config.seed}"

    summary = run_training(config, output_dir=run_dir)

    assert (run_dir / "metrics.json").is_file()
    assert (run_dir / "metrics.csv").is_file()
    assert (run_dir / "test_predictions.npz").is_file()
    assert (run_dir / "high_conf_errors.npz").is_file()
    assert (run_dir / "best_model.pt").is_file()

    with (run_dir / "metrics.json").open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)

    assert loaded["temperature"] > 0.0
    assert loaded["val_nll_after_ts"] <= loaded["val_nll_before_ts"] + 1e-6
    assert loaded["epochs_trained"] == 1
    assert loaded["runtime_sec"] >= 0.0
    assert loaded["param_counts"]["total"] > 0
    assert sum(loaded["uncalibrated"]["ece_details"]["bin_counts"]) == (
        config.dataset.num_test
    )
    assert loaded["calibrated"]["ece"] >= 0.0
    assert summary["loss"] == "bsce_gra"

    preds = np.load(run_dir / "test_predictions.npz")
    assert preds["logits"].shape == (
        config.dataset.num_test,
        config.dataset.num_classes,
    )
    assert preds["probs"].shape == (config.dataset.num_test, config.dataset.num_classes)
    assert preds["labels"].shape == (config.dataset.num_test,)
    # Temperature scaling must not change predicted class argmax.
    assert np.array_equal(preds["predictions"], preds["calibrated_predictions"])

    # Verify summarize_and_plot.py consumes the raw output cleanly.
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from summarize_and_plot import summarize_and_plot

    out_dir = tmp_path / "summary"
    artifacts = summarize_and_plot(raw_dir=raw_dir, output_dir=out_dir)
    assert "efficiency_csv" in artifacts
    assert "efficiency_md" in artifacts
    for artifact_path in artifacts.values():
        assert artifact_path.is_file()
        assert artifact_path.stat().st_size > 0
