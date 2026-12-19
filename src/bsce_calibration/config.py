"""YAML configuration loading, dataclasses, and validation utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_DATASETS = frozenset({"pneumoniamnist", "dermamnist", "synthetic"})
VALID_LOSSES = frozenset({"ce", "focal", "bsce_gra", "bsce_no_detach"})
VALID_OPTIMIZERS = frozenset({"adamw", "sgd"})
VALID_SCHEDULERS = frozenset({"cosine", "none"})


@dataclass
class DatasetConfig:
    """Configuration for MedMNIST or synthetic datasets.

    Attributes:
        name: Dataset identifier (``pneumoniamnist``, ``dermamnist``, or ``synthetic``).
        root: Directory where MedMNIST files are downloaded/cached.
        size: Spatial image resolution (height and width).
        download: Whether to allow downloading MedMNIST archives if missing.
        num_workers: Number of DataLoader worker processes.
        augment: Whether to apply light training-only data augmentation.
        in_channels: Channel count (used for synthetic datasets).
        num_classes: Class count (used for synthetic datasets).
        num_train: Training sample count (used for synthetic datasets).
        num_val: Validation sample count (used for synthetic datasets).
        num_test: Test sample count (used for synthetic datasets).
    """

    name: str = "pneumoniamnist"
    root: str = "data/medmnist"
    size: int = 64
    download: bool = True
    num_workers: int = 2
    augment: bool = True
    in_channels: int = 1
    num_classes: int = 2
    num_train: int = 64
    num_val: int = 32
    num_test: int = 32


@dataclass
class ModelConfig:
    """Configuration for the classification backbone.

    Attributes:
        arch: Architecture name (currently ``resnet18``).
        small_inputs: Use a 3x3 stride-1 stem without initial max-pooling.
    """

    arch: str = "resnet18"
    small_inputs: bool = True


@dataclass
class LossConfig:
    """Configuration for the training loss function.

    Attributes:
        name: One of ``ce``, ``focal``, ``bsce_gra``, or ``bsce_no_detach``.
        gamma: Focusing / uncertainty-weight exponent (must be >= 0).
        norm: Norm order ``r`` for the generalized Brier weight (must be > 0).
    """

    name: str = "bsce_gra"
    gamma: float = 3.0
    norm: float = 2.0


@dataclass
class TrainingConfig:
    """Configuration for optimization and scheduling.

    Attributes:
        epochs: Maximum number of training epochs.
        batch_size: Mini-batch size for train, val, and test loaders.
        lr: Initial learning rate.
        weight_decay: L2 weight decay coefficient.
        optimizer: Optimizer choice (``adamw`` or ``sgd``).
        momentum: Momentum coefficient used when ``optimizer='sgd'``.
        scheduler: Learning rate scheduler (``cosine`` or ``none``).
        early_stopping_patience: Stop early after this many epochs without
            validation CE improvement (0 disables early stopping).
        device: Target device string (``auto``, ``cpu``, or ``cuda``).
        deterministic: Enable deterministic CuDNN / PyTorch algorithms.
        ts_max_iter: Maximum L-BFGS iterations for validation temperature scaling.
        ts_lr: L-BFGS learning rate for validation temperature scaling.
    """

    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    momentum: float = 0.9
    scheduler: str = "cosine"
    early_stopping_patience: int = 10
    device: str = "auto"
    deterministic: bool = True
    ts_max_iter: int = 50
    ts_lr: float = 0.01


@dataclass
class EvaluationConfig:
    """Configuration for calibration and selective prediction metrics.

    Attributes:
        n_bins: Number of equal-width bins for Expected Calibration Error (ECE).
        target_coverages: Coverage levels for selective risk reporting.
        max_error_examples: Maximum number of high-confidence misclassified
            test images to save for visualization.
    """

    n_bins: int = 15
    target_coverages: tuple[float, ...] = (0.8, 0.9, 1.0)
    max_error_examples: int = 16


@dataclass
class OutputConfig:
    """Configuration for experiment artifacts and output directories.

    Attributes:
        root_dir: Base output directory for raw run artifacts.
        save_checkpoint: Whether to save ``best_model.pt`` after training.
    """

    root_dir: str = "results/raw"
    save_checkpoint: bool = True


@dataclass
class ExperimentConfig:
    """Top-level configuration describing a complete experiment.

    Attributes:
        experiment_name: Human-readable identifier for this experiment suite.
        seed: Random seed for the current run.
        seeds: List of seeds used by multi-seed benchmark scripts.
        dataset: Dataset configuration.
        model: Model configuration.
        loss: Loss function configuration.
        training: Optimization and training loop configuration.
        evaluation: Calibration and selective prediction configuration.
        output: Artifact output configuration.
    """

    experiment_name: str = "pneumonia_resnet18"
    seed: int = 42
    seeds: tuple[int, ...] = (42, 43, 44)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the experiment configuration to a JSON/YAML-safe dictionary.

        Returns:
            Nested dictionary representation with tuples converted to lists.
        """
        raw = asdict(self)
        raw["seeds"] = list(self.seeds)
        raw["evaluation"]["target_coverages"] = list(self.evaluation.target_coverages)
        return raw


def validate_config(config: ExperimentConfig) -> None:
    """Validate all fields of an ``ExperimentConfig`` instance.

    Args:
        config: Configuration object to validate.

    Raises:
        ValueError: If any field violates valid ranges or allowed values.
    """
    dataset_name = config.dataset.name.lower()
    if dataset_name not in VALID_DATASETS:
        raise ValueError(
            f"Unsupported dataset '{config.dataset.name}'. "
            f"Expected one of {sorted(VALID_DATASETS)}."
        )
    if config.dataset.size <= 0:
        raise ValueError(f"dataset.size must be > 0, got {config.dataset.size}.")
    if config.dataset.num_workers < 0:
        raise ValueError(
            f"dataset.num_workers must be >= 0, got {config.dataset.num_workers}."
        )
    if dataset_name == "synthetic":
        if config.dataset.in_channels <= 0:
            raise ValueError("dataset.in_channels must be > 0 for synthetic data.")
        if config.dataset.num_classes < 2:
            raise ValueError("dataset.num_classes must be >= 2 for synthetic data.")
        for split_name in ("num_train", "num_val", "num_test"):
            if getattr(config.dataset, split_name) <= 0:
                raise ValueError(f"dataset.{split_name} must be > 0.")

    if config.model.arch.lower() != "resnet18":
        raise ValueError(
            f"Unsupported model architecture '{config.model.arch}'. "
            "Only 'resnet18' is currently supported."
        )

    loss_name = config.loss.name.lower()
    if loss_name not in VALID_LOSSES:
        raise ValueError(
            f"Unsupported loss '{config.loss.name}'. "
            f"Expected one of {sorted(VALID_LOSSES)}."
        )
    if config.loss.gamma < 0.0:
        raise ValueError(f"loss.gamma must be >= 0.0, got {config.loss.gamma}.")
    if config.loss.norm <= 0.0:
        raise ValueError(f"loss.norm must be > 0.0, got {config.loss.norm}.")

    if config.training.epochs < 1:
        raise ValueError(f"training.epochs must be >= 1, got {config.training.epochs}.")
    if config.training.batch_size < 1:
        raise ValueError(
            f"training.batch_size must be >= 1, got {config.training.batch_size}."
        )
    if config.training.lr <= 0.0:
        raise ValueError(f"training.lr must be > 0.0, got {config.training.lr}.")
    if config.training.weight_decay < 0.0:
        raise ValueError(
            f"training.weight_decay must be >= 0.0, got {config.training.weight_decay}."
        )
    if config.training.optimizer.lower() not in VALID_OPTIMIZERS:
        raise ValueError(
            f"Unsupported optimizer '{config.training.optimizer}'. "
            f"Expected one of {sorted(VALID_OPTIMIZERS)}."
        )
    if config.training.scheduler.lower() not in VALID_SCHEDULERS:
        raise ValueError(
            f"Unsupported scheduler '{config.training.scheduler}'. "
            f"Expected one of {sorted(VALID_SCHEDULERS)}."
        )
    if config.training.early_stopping_patience < 0:
        raise ValueError("training.early_stopping_patience must be >= 0.")

    if config.evaluation.n_bins < 1:
        raise ValueError(
            f"evaluation.n_bins must be >= 1, got {config.evaluation.n_bins}."
        )
    for cov in config.evaluation.target_coverages:
        if not (0.0 < cov <= 1.0):
            raise ValueError(f"Each target coverage must lie in (0, 1], got {cov}.")
    if config.evaluation.max_error_examples < 0:
        raise ValueError("evaluation.max_error_examples must be >= 0.")


def _build_section(cls: type[Any], data: dict[str, Any] | None) -> Any:
    """Instantiate a dataclass section while rejecting unknown keys."""
    if data is None:
        return cls()
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping for {cls.__name__}, got {type(data)}.")
    valid_keys = set(cls.__dataclass_fields__.keys())
    unknown = sorted(set(data.keys()) - valid_keys)
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {unknown}")
    return cls(**data)


def load_config(path: Path) -> ExperimentConfig:
    """Load and validate an ``ExperimentConfig`` from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Validated ``ExperimentConfig`` instance.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the YAML structure or field values are invalid.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"YAML root must be a mapping, got {type(raw)}.")

    top_keys = set(ExperimentConfig.__dataclass_fields__.keys())
    unknown_top = sorted(set(raw.keys()) - top_keys)
    if unknown_top:
        raise ValueError(f"Unknown top-level config keys: {unknown_top}")

    eval_data = dict(raw.get("evaluation") or {})
    if "target_coverages" in eval_data:
        eval_data["target_coverages"] = tuple(
            float(c) for c in eval_data["target_coverages"]
        )

    seeds_raw = raw.get("seeds", (42, 43, 44))
    seeds = tuple(int(s) for s in seeds_raw)
    seed = int(raw.get("seed", seeds[0] if seeds else 42))

    config = ExperimentConfig(
        experiment_name=str(raw.get("experiment_name", "pneumonia_resnet18")),
        seed=seed,
        seeds=seeds,
        dataset=_build_section(DatasetConfig, raw.get("dataset")),
        model=_build_section(ModelConfig, raw.get("model")),
        loss=_build_section(LossConfig, raw.get("loss")),
        training=_build_section(TrainingConfig, raw.get("training")),
        evaluation=_build_section(EvaluationConfig, eval_data),
        output=_build_section(OutputConfig, raw.get("output")),
    )
    config.dataset.name = config.dataset.name.lower()
    config.model.arch = config.model.arch.lower()
    config.loss.name = config.loss.name.lower()
    config.training.optimizer = config.training.optimizer.lower()
    config.training.scheduler = config.training.scheduler.lower()

    validate_config(config)
    return config


def save_config(config: ExperimentConfig, path: Path) -> None:
    """Write an ``ExperimentConfig`` to a YAML file.

    Args:
        config: Configuration instance to serialize.
        path: Destination YAML path. Parent directories are created automatically.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.to_dict(), handle, sort_keys=False)
