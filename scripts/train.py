"""CLI script for running a single training and calibration experiment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from bsce_calibration.config import VALID_LOSSES, load_config, validate_config
from bsce_calibration.trainer import run_training

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for single-run training.

    Args:
        argv: Optional list of CLI tokens (defaults to ``sys.argv[1:]``).

    Returns:
        Parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Train a MedMNIST classifier with CE, Focal, BSCE-GRA, or "
            "BSCE-no-detach loss, fit validation Temperature Scaling, and "
            "evaluate calibration and selective prediction metrics."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to a YAML experiment configuration file.",
    )
    parser.add_argument(
        "--loss",
        type=str,
        choices=sorted(VALID_LOSSES),
        default=None,
        help="Optional override for loss.name in the YAML config.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional override for the random seed in the YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write raw metrics, predictions, and checkpoints.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``scripts/train.py``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    config = load_config(args.config)

    if args.loss is not None:
        config.loss.name = args.loss.lower()
    if args.seed is not None:
        config.seed = int(args.seed)

    validate_config(config)
    logger.info(
        "Starting run: dataset=%s loss=%s seed=%d config=%s",
        config.dataset.name,
        config.loss.name,
        config.seed,
        args.config,
    )
    summary = run_training(config, output_dir=args.output_dir)
    logger.info(
        "Completed run: acc=%.4f nll=%.4f->%.4f ece=%.4f->%.4f aurc=%.4f",
        summary["uncalibrated"]["accuracy"],
        summary["uncalibrated"]["nll"],
        summary["calibrated"]["nll"],
        summary["uncalibrated"]["ece"],
        summary["calibrated"]["ece"],
        summary["calibrated"]["aurc"],
    )


if __name__ == "__main__":
    main()
