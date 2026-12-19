"""Unified training, validation temperature scaling, and test evaluation loop."""

from __future__ import annotations

import copy
import csv
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bsce_calibration.calibration import TemperatureScaler
from bsce_calibration.config import ExperimentConfig
from bsce_calibration.data import DataSplits, build_dataloaders
from bsce_calibration.losses import build_loss
from bsce_calibration.metrics import evaluate_predictions, logits_to_probs
from bsce_calibration.models import build_model, count_parameters
from bsce_calibration.seed import seed_everything

logger = logging.getLogger(__name__)


def resolve_device(device_spec: str) -> torch.device:
    """Resolve a device string (``auto``, ``cpu``, or ``cuda``).

    Args:
        device_spec: Requested device setting.

    Returns:
        Concrete ``torch.device`` instance.
    """
    spec = device_spec.lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(spec)


def _flatten_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    """Flatten nested summary metrics into a single CSV-ready row."""
    row: dict[str, Any] = {
        "experiment_name": summary["experiment_name"],
        "dataset": summary["dataset"],
        "loss": summary["loss"],
        "seed": summary["seed"],
        "gamma": summary["gamma"],
        "norm": summary["norm"],
        "epochs_trained": summary["epochs_trained"],
        "best_epoch": summary["best_epoch"],
        "runtime_sec": summary["runtime_sec"],
        "peak_gpu_memory_mb": summary["peak_gpu_memory_mb"],
        "params_total": summary["param_counts"]["total"],
        "params_trainable": summary["param_counts"]["trainable"],
        "temperature": summary["temperature"],
        "val_nll_before_ts": summary["val_nll_before_ts"],
        "val_nll_after_ts": summary["val_nll_after_ts"],
    }
    for prefix in ("uncalibrated", "calibrated"):
        metrics = summary[prefix]
        for key, value in metrics.items():
            if key == "ece_details":
                continue
            row[f"{prefix}_{key}"] = value
    return row


def _collect_outputs(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
    keep_images: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray | None]:
    """Run inference over a loader and concatenate logits, labels, and images."""
    model.eval()
    logits_list: list[torch.Tensor] = []
    labels_list: list[torch.Tensor] = []
    images_list: list[np.ndarray] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True).view(-1).long()
            logits = model(images)
            logits_list.append(logits.detach().cpu())
            labels_list.append(labels.detach().cpu())
            if keep_images:
                images_list.append(images.detach().cpu().numpy())

    all_logits = torch.cat(logits_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0)
    all_images = np.concatenate(images_list, axis=0) if keep_images else None
    return all_logits, all_labels, all_images


def _save_high_conf_errors(
    output_path: Path,
    images: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    max_examples: int,
) -> int:
    """Save the top-K highest-confidence misclassified test images."""
    preds = np.argmax(probs, axis=1)
    confs = np.max(probs, axis=1)
    wrong_indices = np.where(preds != labels)[0]

    if wrong_indices.size == 0 or max_examples <= 0:
        np.savez_compressed(
            output_path,
            images=np.empty((0, *images.shape[1:]), dtype=np.float32),
            labels=np.empty((0,), dtype=np.int64),
            predictions=np.empty((0,), dtype=np.int64),
            confidences=np.empty((0,), dtype=np.float64),
            indices=np.empty((0,), dtype=np.int64),
        )
        return 0

    ranked = wrong_indices[np.argsort(-confs[wrong_indices], kind="mergesort")]
    selected = ranked[:max_examples]
    np.savez_compressed(
        output_path,
        images=images[selected].astype(np.float32),
        labels=labels[selected].astype(np.int64),
        predictions=preds[selected].astype(np.int64),
        confidences=confs[selected].astype(np.float64),
        indices=selected.astype(np.int64),
    )
    return int(selected.size)


class Trainer:
    """End-to-end trainer with strict train/val/test separation.

    Training updates use only ``train_loader``. Checkpoint selection, early
    stopping, and L-BFGS temperature scaling use only ``val_loader``. The held-out
    ``test_loader`` is evaluated once after training and calibration complete.

    Args:
        config: Validated experiment configuration.
        data_splits: Optional pre-built ``DataSplits`` (useful for testing).
    """

    def __init__(
        self,
        config: ExperimentConfig,
        data_splits: DataSplits | None = None,
    ) -> None:
        self.config = config
        self.device = resolve_device(config.training.device)
        seed_everything(config.seed, deterministic=config.training.deterministic)

        self.splits = (
            data_splits
            if data_splits is not None
            else build_dataloaders(config, seed=config.seed)
        )
        self.model = build_model(
            config.model,
            in_channels=self.splits.in_channels,
            num_classes=self.splits.num_classes,
        ).to(self.device)
        self.param_counts = count_parameters(self.model)
        self.criterion = build_loss(
            name=config.loss.name,
            gamma=config.loss.gamma,
            norm=config.loss.norm,
            reduction="mean",
        )
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

    def _build_optimizer(self) -> torch.optim.Optimizer:
        tr = self.config.training
        if tr.optimizer == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=tr.lr,
                weight_decay=tr.weight_decay,
            )
        return torch.optim.SGD(
            self.model.parameters(),
            lr=tr.lr,
            momentum=tr.momentum,
            weight_decay=tr.weight_decay,
        )

    def _build_scheduler(self) -> torch.optim.lr_scheduler.LRScheduler | None:
        tr = self.config.training
        if tr.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, tr.epochs),
            )
        return None

    def _train_one_epoch(self) -> float:
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for images, labels in self.splits.train_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True).view(-1).long()

            self.optimizer.zero_grad()
            logits = self.model(images)
            loss = self.criterion(logits, labels)
            loss.backward()
            self.optimizer.step()

            batch_size = labels.shape[0]
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

        return total_loss / max(1, total_samples)

    def _evaluate_val_nll(self) -> tuple[float, float]:
        val_logits, val_labels, _ = _collect_outputs(
            self.model,
            self.splits.val_loader,
            self.device,
            keep_images=False,
        )
        val_nll = float(F.cross_entropy(val_logits, val_labels).item())
        val_acc = float((val_logits.argmax(dim=1) == val_labels).float().mean().item())
        return val_nll, val_acc

    def fit_and_evaluate(self, output_dir: Path) -> dict[str, Any]:
        """Train, calibrate on validation logits, evaluate test set, and save artifacts.

        Args:
            output_dir: Directory where raw metrics, predictions, and checkpoints
                will be written.

        Returns:
            Full summary dictionary written to ``metrics.json``.
        """
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        start_time = time.perf_counter()
        best_val_nll = float("inf")
        best_epoch = 0
        best_state = copy.deepcopy(self.model.state_dict())
        patience = self.config.training.early_stopping_patience
        epochs_without_improve = 0
        history: list[dict[str, float]] = []

        for epoch in range(1, self.config.training.epochs + 1):
            train_loss = self._train_one_epoch()
            if self.scheduler is not None:
                self.scheduler.step()
            val_nll, val_acc = self._evaluate_val_nll()
            current_lr = float(self.optimizer.param_groups[0]["lr"])

            history.append(
                {
                    "epoch": float(epoch),
                    "train_loss": train_loss,
                    "val_nll": val_nll,
                    "val_acc": val_acc,
                    "lr": current_lr,
                }
            )
            logger.info(
                "[%s | seed=%d | epoch=%d/%d] train_loss=%.4f val_nll=%.4f "
                "val_acc=%.4f lr=%.2e",
                self.config.loss.name,
                self.config.seed,
                epoch,
                self.config.training.epochs,
                train_loss,
                val_nll,
                val_acc,
                current_lr,
            )

            if val_nll < best_val_nll:
                best_val_nll = val_nll
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if patience > 0 and epochs_without_improve >= patience:
                    logger.info(
                        "Early stopping triggered at epoch %d (best epoch=%d).",
                        epoch,
                        best_epoch,
                    )
                    break

        # Restore best validation checkpoint before calibration and final testing.
        self.model.load_state_dict(best_state)
        if self.config.output.save_checkpoint:
            torch.save(best_state, out_path / "best_model.pt")

        # Fit scalar temperature strictly on the validation set.
        val_logits, val_labels, _ = _collect_outputs(
            self.model,
            self.splits.val_loader,
            self.device,
            keep_images=False,
        )
        val_nll_before_ts = float(F.cross_entropy(val_logits, val_labels).item())
        scaler = TemperatureScaler(init_temperature=1.0)
        temperature = scaler.fit(
            val_logits,
            val_labels,
            max_iter=self.config.training.ts_max_iter,
            lr=self.config.training.ts_lr,
        )
        with torch.no_grad():
            val_nll_after_ts = float(
                F.cross_entropy(scaler(val_logits), val_labels).item()
            )

        # Single final evaluation on the held-out test set.
        test_logits, test_labels, test_images = _collect_outputs(
            self.model,
            self.splits.test_loader,
            self.device,
            keep_images=True,
        )
        with torch.no_grad():
            cal_test_logits = scaler(test_logits)

        uncal_metrics = evaluate_predictions(
            test_logits,
            test_labels,
            n_bins=self.config.evaluation.n_bins,
            target_coverages=self.config.evaluation.target_coverages,
        )
        cal_metrics = evaluate_predictions(
            cal_test_logits,
            test_labels,
            n_bins=self.config.evaluation.n_bins,
            target_coverages=self.config.evaluation.target_coverages,
        )

        runtime_sec = float(time.perf_counter() - start_time)
        peak_gpu_mb = (
            float(torch.cuda.max_memory_allocated(self.device) / (1024.0**2))
            if self.device.type == "cuda"
            else 0.0
        )

        # Save per-sample test predictions.
        logits_np = test_logits.numpy()
        cal_logits_np = cal_test_logits.numpy()
        probs_np = logits_to_probs(logits_np)
        cal_probs_np = logits_to_probs(cal_logits_np)
        labels_np = test_labels.numpy()

        np.savez_compressed(
            out_path / "test_predictions.npz",
            logits=logits_np,
            probs=probs_np,
            calibrated_logits=cal_logits_np,
            calibrated_probs=cal_probs_np,
            labels=labels_np,
            predictions=np.argmax(probs_np, axis=1),
            calibrated_predictions=np.argmax(cal_probs_np, axis=1),
            class_names=np.asarray(self.splits.class_names),
        )

        num_saved_errors = 0
        if test_images is not None:
            num_saved_errors = _save_high_conf_errors(
                output_path=out_path / "high_conf_errors.npz",
                images=test_images,
                labels=labels_np,
                probs=cal_probs_np,
                max_examples=self.config.evaluation.max_error_examples,
            )

        summary: dict[str, Any] = {
            "experiment_name": self.config.experiment_name,
            "dataset": self.config.dataset.name,
            "loss": self.config.loss.name,
            "seed": self.config.seed,
            "gamma": self.config.loss.gamma,
            "norm": self.config.loss.norm,
            "device": str(self.device),
            "class_names": list(self.splits.class_names),
            "split_sizes": self.splits.split_sizes,
            "param_counts": self.param_counts,
            "epochs_trained": len(history),
            "best_epoch": best_epoch,
            "best_val_nll": best_val_nll,
            "runtime_sec": runtime_sec,
            "peak_gpu_memory_mb": peak_gpu_mb,
            "temperature": temperature,
            "val_nll_before_ts": val_nll_before_ts,
            "val_nll_after_ts": val_nll_after_ts,
            "num_saved_error_examples": num_saved_errors,
            "uncalibrated": uncal_metrics,
            "calibrated": cal_metrics,
            "history": history,
            "config": self.config.to_dict(),
        }

        with (out_path / "metrics.json").open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

        flat_row = _flatten_metrics(summary)
        with (out_path / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flat_row.keys()))
            writer.writeheader()
            writer.writerow(flat_row)

        logger.info(
            "Saved results to %s (runtime=%.2fs, peak_gpu=%.1fMB, T=%.4f, "
            "test_acc=%.4f, ece=%.4f->%.4f, aurc=%.4f).",
            out_path,
            runtime_sec,
            peak_gpu_mb,
            temperature,
            uncal_metrics["accuracy"],
            uncal_metrics["ece"],
            cal_metrics["ece"],
            cal_metrics["aurc"],
        )
        return summary


def run_training(
    config: ExperimentConfig,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Convenience entry point to train, calibrate, evaluate, and save artifacts.

    Args:
        config: Validated experiment configuration.
        output_dir: Optional override for the artifact output directory. Defaults
            to ``<config.output.root_dir>/<dataset>/<loss>/seed_<seed>``.

    Returns:
        Summary dictionary saved to ``metrics.json``.
    """
    target_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(config.output.root_dir)
        / config.dataset.name
        / config.loss.name
        / f"seed_{config.seed}"
    )
    trainer = Trainer(config)
    return trainer.fit_and_evaluate(target_dir)
