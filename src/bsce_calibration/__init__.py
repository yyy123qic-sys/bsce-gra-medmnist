"""BSCE-GRA reproduction package for MedMNIST calibration & selective prediction."""

from bsce_calibration.calibration import TemperatureScaler
from bsce_calibration.config import ExperimentConfig, load_config, save_config
from bsce_calibration.losses import BSCEGRALoss, CELoss, FocalLoss, build_loss
from bsce_calibration.metrics import (
    ECEResult,
    RiskCoverageResult,
    compute_accuracy,
    compute_auroc,
    compute_brier_score,
    compute_ece,
    compute_macro_f1,
    compute_nll,
    compute_risk_coverage,
    evaluate_predictions,
)
from bsce_calibration.models import MedMNISTResNet18, build_model, count_parameters
from bsce_calibration.seed import seed_everything
from bsce_calibration.trainer import Trainer, run_training

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BSCEGRALoss",
    "CELoss",
    "ECEResult",
    "ExperimentConfig",
    "FocalLoss",
    "MedMNISTResNet18",
    "RiskCoverageResult",
    "TemperatureScaler",
    "Trainer",
    "build_loss",
    "build_model",
    "compute_accuracy",
    "compute_auroc",
    "compute_brier_score",
    "compute_ece",
    "compute_macro_f1",
    "compute_nll",
    "compute_risk_coverage",
    "count_parameters",
    "evaluate_predictions",
    "load_config",
    "run_training",
    "save_config",
    "seed_everything",
]
