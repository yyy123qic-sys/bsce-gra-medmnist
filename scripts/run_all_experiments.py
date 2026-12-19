"""Run the full 4-loss x 3-seed benchmark matrix with checkpoint resumption."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from bsce_calibration.config import load_config, validate_config
from bsce_calibration.trainer import run_training

logger = logging.getLogger(__name__)

DEFAULT_LOSSES: tuple[str, ...] = ("ce", "focal", "bsce_gra", "bsce_no_detach")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the resumable multi-run benchmark script."""
    parser = argparse.ArgumentParser(
        description=(
            "Run CE, Focal, BSCE-GRA, and BSCE-no-detach across all configured "
            "seeds with disconnect-safe checkpointing."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to the YAML experiment configuration file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base directory for raw results and experiment_state.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run experiments even if completed artifacts already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Log planned runs and skip status without executing training.",
    )
    return parser.parse_args(argv)


def _is_run_complete(run_dir: Path) -> bool:
    """Return True when a run has both metrics JSON and test predictions."""
    return (run_dir / "metrics.json").is_file() and (
        run_dir / "test_predictions.npz"
    ).is_file()


def _load_state(state_path: Path) -> dict[str, Any]:
    """Load resume state JSON if present, otherwise initialize an empty record."""
    if state_path.is_file():
        with state_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    return {"completed": {}, "updated_at": None}


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    """Persist resume state JSON atomically."""
    state["updated_at"] = datetime.now(UTC).isoformat()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as handle:
        json.dump(state, handle, indent=2)
    tmp_path.replace(state_path)


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``scripts/run_all_experiments.py``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    base_config = load_config(args.config)
    base_output = (
        Path(args.output_dir)
        if args.output_dir is not None
        else Path(base_config.output.root_dir)
    )
    state_path = base_output / base_config.dataset.name / "experiment_state.json"
    state = _load_state(state_path)

    jobs = [
        (loss_name, int(seed))
        for loss_name in DEFAULT_LOSSES
        for seed in base_config.seeds
    ]
    logger.info(
        "Planned %d runs (losses=%s, seeds=%s) -> %s",
        len(jobs),
        list(DEFAULT_LOSSES),
        list(base_config.seeds),
        base_output,
    )

    for idx, (loss_name, seed) in enumerate(jobs, start=1):
        run_key = f"{base_config.dataset.name}/{loss_name}/seed_{seed}"
        run_dir = base_output / base_config.dataset.name / loss_name / f"seed_{seed}"

        if not args.force and _is_run_complete(run_dir):
            logger.info("[%d/%d] SKIP (already complete): %s", idx, len(jobs), run_key)
            state["completed"][run_key] = {
                "run_dir": str(run_dir),
                "status": "completed",
            }
            continue

        if args.dry_run:
            logger.info("[%d/%d] DRY-RUN (would execute): %s", idx, len(jobs), run_key)
            continue

        logger.info("[%d/%d] RUNNING: %s", idx, len(jobs), run_key)
        run_config = copy.deepcopy(base_config)
        run_config.loss.name = loss_name
        run_config.seed = seed
        run_config.output.root_dir = str(base_output)
        validate_config(run_config)

        summary = run_training(run_config, output_dir=run_dir)
        state["completed"][run_key] = {
            "run_dir": str(run_dir),
            "status": "completed",
            "temperature": summary["temperature"],
            "test_acc": summary["uncalibrated"]["accuracy"],
            "test_ece_cal": summary["calibrated"]["ece"],
            "test_aurc_cal": summary["calibrated"]["aurc"],
            "runtime_sec": summary["runtime_sec"],
        }
        _save_state(state_path, state)

    if not args.dry_run:
        _save_state(state_path, state)
    logger.info("Finished all requested jobs. Resume state saved to %s.", state_path)


if __name__ == "__main__":
    main()
