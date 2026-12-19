"""Dataset loading utilities for MedMNIST v2 and synthetic offline tests."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from bsce_calibration.config import ExperimentConfig
from bsce_calibration.seed import make_generator, seed_worker

logger = logging.getLogger(__name__)


@dataclass
class DataSplits:
    """Container bundling strictly separated train, val, and test DataLoaders.

    Attributes:
        train_loader: Training DataLoader (shuffling and optional augmentation).
        val_loader: Validation DataLoader (no shuffling, no augmentation).
        test_loader: Held-out test DataLoader (no shuffling, no augmentation).
        in_channels: Input image channel count.
        num_classes: Number of target classes.
        class_names: Human-readable class label mapping strings.
        split_sizes: Sample counts for ``train``, ``val``, and ``test``.
    """

    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
    test_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]]
    in_channels: int
    num_classes: int
    class_names: tuple[str, ...]
    split_sizes: dict[str, int]


class SyntheticMedMNISTDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Deterministic in-memory synthetic image dataset for smoke tests and CI.

    Generates weakly separable Gaussian-textured images per class so a short
    1-epoch training run behaves realistically without any network access.

    Args:
        num_samples: Number of images in this split.
        in_channels: Number of channels (e.g. 1 or 3).
        size: Height and width of each square image.
        num_classes: Number of target classes.
        seed: Deterministic seed unique to each split.
    """

    def __init__(
        self,
        num_samples: int,
        in_channels: int,
        size: int,
        num_classes: int,
        seed: int,
    ) -> None:
        super().__init__()
        rng = np.random.default_rng(seed)
        labels = np.arange(num_samples, dtype=np.int64) % num_classes
        rng.shuffle(labels)

        images = rng.normal(
            loc=0.0,
            scale=0.5,
            size=(num_samples, in_channels, size, size),
        ).astype(np.float32)

        # Add a mild class-dependent intensity offset so predictions can learn.
        for cls_idx in range(num_classes):
            mask = labels == cls_idx
            offset = (cls_idx - (num_classes - 1) / 2.0) * 0.6
            images[mask] += offset

        self.images = torch.from_numpy(images)
        self.labels = torch.from_numpy(labels)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[index], self.labels[index]


class MedMNISTWrapper(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Wrapper converting MedMNIST PIL images and ``(1,)`` labels to tensors.

    Args:
        dataset: Underlying ``medmnist`` dataset instance.
        transform: Torchvision transform applied to each PIL image.
    """

    def __init__(self, dataset: Any, transform: transforms.Compose) -> None:
        super().__init__()
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, label = self.dataset[index]
        tensor_image = self.transform(image)
        scalar_label = torch.tensor(np.asarray(label).reshape(-1)[0], dtype=torch.long)
        return tensor_image, scalar_label


def _build_transforms(
    in_channels: int,
    size: int,
    augment: bool,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Create training (optionally augmented) and clean eval transforms."""
    mean = [0.5] * in_channels
    std = [0.5] * in_channels

    eval_ops = [
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ]
    if augment:
        train_ops: list[Any] = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(size, padding=max(2, size // 16)),
            *eval_ops,
        ]
    else:
        train_ops = list(eval_ops)

    return transforms.Compose(train_ops), transforms.Compose(eval_ops)


def build_dataloaders(config: ExperimentConfig, seed: int) -> DataSplits:
    """Build strictly separated train, validation, and test DataLoaders.

    Args:
        config: Validated experiment configuration.
        seed: Random seed controlling DataLoader shuffling and worker seeding.

    Returns:
        ``DataSplits`` object containing all three loaders and metadata.

    Raises:
        ValueError: If the requested dataset name is unsupported.
    """
    ds_cfg = config.dataset
    name = ds_cfg.name.lower()
    batch_size = config.training.batch_size
    num_workers = ds_cfg.num_workers

    if name == "synthetic":
        train_ds: Dataset[tuple[torch.Tensor, torch.Tensor]] = SyntheticMedMNISTDataset(
            num_samples=ds_cfg.num_train,
            in_channels=ds_cfg.in_channels,
            size=ds_cfg.size,
            num_classes=ds_cfg.num_classes,
            seed=seed,
        )
        val_ds: Dataset[tuple[torch.Tensor, torch.Tensor]] = SyntheticMedMNISTDataset(
            num_samples=ds_cfg.num_val,
            in_channels=ds_cfg.in_channels,
            size=ds_cfg.size,
            num_classes=ds_cfg.num_classes,
            seed=seed + 10_000,
        )
        test_ds: Dataset[tuple[torch.Tensor, torch.Tensor]] = SyntheticMedMNISTDataset(
            num_samples=ds_cfg.num_test,
            in_channels=ds_cfg.in_channels,
            size=ds_cfg.size,
            num_classes=ds_cfg.num_classes,
            seed=seed + 20_000,
        )
        in_channels = ds_cfg.in_channels
        num_classes = ds_cfg.num_classes
        class_names = tuple(f"class_{i}" for i in range(num_classes))
    else:
        # Lazy import keeps offline tests fast and independent of medmnist downloads.
        import medmnist
        from medmnist import INFO

        if name not in INFO:
            raise ValueError(f"Dataset '{name}' not found in medmnist.INFO.")

        info = INFO[name]
        data_class = getattr(medmnist, info["python_class"])
        in_channels = int(info["n_channels"])
        label_map = info["label"]
        class_names = tuple(str(label_map[str(i)]) for i in range(len(label_map)))
        num_classes = len(class_names)

        root_path = Path(ds_cfg.root)
        root_path.mkdir(parents=True, exist_ok=True)
        train_tf, eval_tf = _build_transforms(
            in_channels=in_channels,
            size=ds_cfg.size,
            augment=ds_cfg.augment,
        )

        # Load official splits strictly independently to prevent any data leakage.
        train_raw = data_class(
            split="train",
            download=ds_cfg.download,
            size=ds_cfg.size,
            root=str(root_path),
        )
        val_raw = data_class(
            split="val",
            download=ds_cfg.download,
            size=ds_cfg.size,
            root=str(root_path),
        )
        test_raw = data_class(
            split="test",
            download=ds_cfg.download,
            size=ds_cfg.size,
            root=str(root_path),
        )

        train_ds = MedMNISTWrapper(train_raw, transform=train_tf)
        val_ds = MedMNISTWrapper(val_raw, transform=eval_tf)
        test_ds = MedMNISTWrapper(test_raw, transform=eval_tf)

    pin_memory = torch.cuda.is_available()
    generator = make_generator(seed)
    worker_init = seed_worker if num_workers > 0 else None

    train_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init,
        generator=generator,
    )
    val_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader: DataLoader[tuple[torch.Tensor, torch.Tensor]] = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    split_sizes = {
        "train": len(train_ds),
        "val": len(val_ds),
        "test": len(test_ds),
    }
    logger.info(
        "Prepared dataset '%s' (size=%d, channels=%d, classes=%d, splits=%s).",
        name,
        ds_cfg.size,
        in_channels,
        num_classes,
        split_sizes,
    )
    return DataSplits(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        in_channels=in_channels,
        num_classes=num_classes,
        class_names=class_names,
        split_sizes=split_sizes,
    )
