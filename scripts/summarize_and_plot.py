"""Aggregate raw experiment metrics and generate calibration/risk figures."""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bsce_calibration.metrics import compute_ece, compute_risk_coverage

logger = logging.getLogger(__name__)

LOSS_ORDER: tuple[str, ...] = ("ce", "focal", "bsce_gra", "bsce_no_detach")
LOSS_LABELS: dict[str, str] = {
    "ce": "CE",
    "focal": "Focal",
    "bsce_gra": "BSCE-GRA",
    "bsce_no_detach": "BSCE (no detach)",
}
SCALAR_METRICS: tuple[str, ...] = (
    "accuracy",
    "auroc",
    "macro_f1",
    "nll",
    "brier",
    "ece",
    "aurc",
    "risk_at_80",
    "risk_at_90",
    "risk_at_100",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for summary table and plotting."""
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate mean±std tables from results/raw/ and plot reliability "
            "diagrams, Risk-Coverage curves, and high-confidence error cases."
        )
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("results/raw"),
        help="Root directory containing per-run metrics.json files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory where tables/ and figures/ will be created.",
    )
    parser.add_argument(
        "--n-bins",
        type=int,
        default=15,
        help="Number of bins used in reliability diagrams.",
    )
    return parser.parse_args(argv)


def _discover_runs(raw_dir: Path) -> list[tuple[Path, dict[str, Any]]]:
    """Recursively discover completed runs with ``metrics.json``."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw results directory does not exist: {raw_dir}")
    runs: list[tuple[Path, dict[str, Any]]] = []
    for metrics_path in sorted(raw_dir.rglob("metrics.json")):
        with metrics_path.open("r", encoding="utf-8") as handle:
            runs.append((metrics_path.parent, json.load(handle)))
    return runs


def _loss_sort_key(loss_name: str) -> tuple[int, str]:
    if loss_name in LOSS_ORDER:
        return (LOSS_ORDER.index(loss_name), loss_name)
    return (len(LOSS_ORDER), loss_name)


def _format_mean_std(values: list[float], precision: int = 4) -> str:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return "nan"
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return f"{mean:.{precision}f} ± {std:.{precision}f}"


def _mean_std_pair(values: list[float]) -> tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return mean, std


def build_summary_tables(
    runs: list[tuple[Path, dict[str, Any]]],
    tables_dir: Path,
) -> pd.DataFrame:
    """Aggregate mean and standard deviation across seeds per dataset/loss.

    Writes both ``summary_metrics.csv`` (wide format containing all Raw and TS
    mean/std/formatted columns) and ``summary_metrics.md`` (paired Raw and TS
    rows comparing calibration before and after temperature scaling, including
    ``Macro-F1`` and selective risk at 80%/90%/100% coverage).

    Args:
        runs: List of ``(run_dir, metrics_dict)`` pairs.
        tables_dir: Output directory for CSV and Markdown tables.

    Returns:
        Aggregated pandas DataFrame.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for _, summary in runs:
        grouped[(summary["dataset"], summary["loss"])].append(summary)

    rows: list[dict[str, Any]] = []
    md_rows: list[str] = []
    sorted_keys = sorted(grouped.keys(), key=lambda k: (k[0], _loss_sort_key(k[1])))

    for dataset, loss in sorted_keys:
        items = grouped[(dataset, loss)]
        temps = [float(item["temperature"]) for item in items]
        temp_mean, temp_std = _mean_std_pair(temps)
        temp_fmt = _format_mean_std(temps)
        row: dict[str, Any] = {
            "dataset": dataset,
            "loss": loss,
            "n_seeds": len(items),
            "temp_mean": temp_mean,
            "temp_std": temp_std,
            "temp_fmt": temp_fmt,
        }
        for regime in ("uncalibrated", "calibrated"):
            for metric in SCALAR_METRICS:
                vals = [float(item[regime].get(metric, np.nan)) for item in items]
                mean_val, std_val = _mean_std_pair(vals)
                row[f"{regime}_{metric}_mean"] = mean_val
                row[f"{regime}_{metric}_std"] = std_val
                row[f"{regime}_{metric}_fmt"] = _format_mean_std(vals)

        rows.append(row)
        loss_label = LOSS_LABELS.get(loss, loss)
        for regime, regime_label, temp_cell in (
            ("uncalibrated", "Raw", "1.0000"),
            ("calibrated", "TS", temp_fmt),
        ):
            md_cells = [
                dataset,
                loss_label,
                str(len(items)),
                regime_label,
                temp_cell,
                row[f"{regime}_accuracy_fmt"],
                row[f"{regime}_auroc_fmt"],
                row[f"{regime}_macro_f1_fmt"],
                row[f"{regime}_nll_fmt"],
                row[f"{regime}_brier_fmt"],
                row[f"{regime}_ece_fmt"],
                row[f"{regime}_aurc_fmt"],
                row[f"{regime}_risk_at_80_fmt"],
                row[f"{regime}_risk_at_90_fmt"],
                row[f"{regime}_risk_at_100_fmt"],
            ]
            md_rows.append("| " + " | ".join(md_cells) + " |")

    df = pd.DataFrame(rows)
    csv_path = tables_dir / "summary_metrics.csv"
    df.to_csv(csv_path, index=False)

    md_header = [
        "| Dataset | Loss | Seeds | Regime | Temp (T) | Acc | AUROC | Macro-F1 | "
        "NLL | Brier | ECE | AURC | Risk@80% | Risk@90% | Risk@100% |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | "
        ":---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    md_path = tables_dir / "summary_metrics.md"
    md_path.write_text("\n".join(md_header + md_rows) + "\n", encoding="utf-8")
    logger.info("Wrote summary tables to %s and %s.", csv_path, md_path)
    return df


def build_efficiency_tables(
    runs: list[tuple[Path, dict[str, Any]]],
    tables_dir: Path,
) -> pd.DataFrame:
    """Aggregate resource and efficiency statistics from raw metrics JSON.

    Reads parameter counts, epochs trained, total runtime, derived time per
    epoch, GPU peak memory, and optional inference latency directly from
    ``metrics.json``. Writes ``efficiency_summary.csv`` and
    ``efficiency_summary.md``.

    Args:
        runs: List of ``(run_dir, metrics_dict)`` pairs.
        tables_dir: Output directory for CSV and Markdown tables.

    Returns:
        Aggregated efficiency pandas DataFrame.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for _, summary in runs:
        grouped[(summary["dataset"], summary["loss"])].append(summary)

    rows: list[dict[str, Any]] = []
    md_rows: list[str] = []
    any_missing_latency = False
    sorted_keys = sorted(grouped.keys(), key=lambda k: (k[0], _loss_sort_key(k[1])))

    for dataset, loss in sorted_keys:
        items = grouped[(dataset, loss)]
        params_total = int(items[0]["param_counts"]["total"])
        params_trainable = int(items[0]["param_counts"]["trainable"])
        epochs_vals = [float(item["epochs_trained"]) for item in items]
        runtime_vals = [float(item["runtime_sec"]) for item in items]
        sec_per_epoch_vals = [
            float(item["runtime_sec"]) / max(1.0, float(item["epochs_trained"]))
            for item in items
        ]
        gpu_vals = [float(item["peak_gpu_memory_mb"]) for item in items]
        latency_vals = [
            float(item["inference_latency_ms"])
            for item in items
            if item.get("inference_latency_ms") is not None
        ]

        epochs_mean, epochs_std = _mean_std_pair(epochs_vals)
        runtime_mean, runtime_std = _mean_std_pair(runtime_vals)
        spe_mean, spe_std = _mean_std_pair(sec_per_epoch_vals)
        gpu_mean, gpu_std = _mean_std_pair(gpu_vals)

        runtime_fmt = _format_mean_std(runtime_vals, precision=2)
        spe_fmt = _format_mean_std(sec_per_epoch_vals, precision=2)
        gpu_fmt = _format_mean_std(gpu_vals, precision=2)
        params_fmt = f"{params_total / 1e6:.2f}M ({params_total:,})"
        epochs_str = (
            f"{int(round(epochs_mean))}"
            if epochs_std == 0.0
            else f"{epochs_mean:.1f} ± {epochs_std:.1f}"
        )

        if len(latency_vals) == len(items) and latency_vals:
            lat_mean, lat_std = _mean_std_pair(latency_vals)
            lat_fmt = _format_mean_std(latency_vals, precision=3)
        else:
            any_missing_latency = True
            lat_mean, lat_std = float("nan"), float("nan")
            lat_fmt = "N/A (not logged)"

        rows.append(
            {
                "dataset": dataset,
                "loss": loss,
                "n_seeds": len(items),
                "params_total": params_total,
                "params_trainable": params_trainable,
                "epochs_mean": epochs_mean,
                "epochs_std": epochs_std,
                "runtime_sec_mean": runtime_mean,
                "runtime_sec_std": runtime_std,
                "runtime_sec_fmt": runtime_fmt,
                "sec_per_epoch_mean": spe_mean,
                "sec_per_epoch_std": spe_std,
                "sec_per_epoch_fmt": spe_fmt,
                "inference_latency_ms_mean": lat_mean,
                "inference_latency_ms_std": lat_std,
                "inference_latency_ms_fmt": lat_fmt,
                "peak_gpu_memory_mb_mean": gpu_mean,
                "peak_gpu_memory_mb_std": gpu_std,
                "peak_gpu_memory_mb_fmt": gpu_fmt,
            }
        )
        md_rows.append(
            "| "
            + " | ".join(
                [
                    dataset,
                    LOSS_LABELS.get(loss, loss),
                    str(len(items)),
                    params_fmt,
                    epochs_str,
                    runtime_fmt,
                    spe_fmt,
                    lat_fmt,
                    gpu_fmt,
                ]
            )
            + " |"
        )

    df = pd.DataFrame(rows)
    csv_path = tables_dir / "efficiency_summary.csv"
    df.to_csv(csv_path, index=False)

    md_lines = [
        "| Dataset | Loss | Seeds | Params (Total/Trainable) | Epochs | "
        "Train Time (s) | Time/Epoch (s) | Inference Latency (ms) | "
        "Peak GPU Mem (MB) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *md_rows,
    ]
    if any_missing_latency:
        md_lines.extend(
            [
                "",
                "> 注：Colab 正式训练的 `metrics.json` 未单独计时记录"
                "`inference_latency_ms`（故标为 `N/A (not logged)`）；四种损失"
                "在推理阶段完全共享相同的 `MedMNISTResNet18` 前向计算图"
                "（温度缩放仅增加一次标量除法 `logits / T`）。",
            ]
        )

    md_path = tables_dir / "efficiency_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    logger.info("Wrote efficiency tables to %s and %s.", csv_path, md_path)
    return df


def plot_reliability_diagrams(
    runs: list[tuple[Path, dict[str, Any]]],
    figures_dir: Path,
    n_bins: int = 15,
) -> Path:
    """Plot uncalibrated and temperature-scaled reliability diagrams with bin counts."""
    by_loss: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = defaultdict(
        list
    )
    for run_dir, summary in runs:
        pred_file = run_dir / "test_predictions.npz"
        if not pred_file.is_file():
            continue
        data = np.load(pred_file)
        by_loss[summary["loss"]].append(
            (data["probs"], data["calibrated_probs"], data["labels"])
        )

    losses = sorted(by_loss.keys(), key=_loss_sort_key)
    n_cols = max(1, len(losses))
    fig = plt.figure(figsize=(4.6 * n_cols, 9.2))
    outer = gridspec.GridSpec(
        2,
        n_cols,
        figure=fig,
        hspace=0.34,
        wspace=0.22,
        left=0.06,
        right=0.98,
        top=0.93,
        bottom=0.07,
    )
    centers = (np.arange(n_bins) + 0.5) / n_bins
    width = 1.0 / n_bins * 0.84

    for col, loss in enumerate(losses):
        raw_probs = np.concatenate([x[0] for x in by_loss[loss]], axis=0)
        cal_probs = np.concatenate([x[1] for x in by_loss[loss]], axis=0)
        labels = np.concatenate([x[2] for x in by_loss[loss]], axis=0)

        for row_idx, (title_suffix, probs) in enumerate(
            (("Uncalibrated", raw_probs), ("Temp-Scaled", cal_probs))
        ):
            inner = outer[row_idx, col].subgridspec(
                2, 1, height_ratios=[3.2, 1.3], hspace=0.08
            )
            ax_rel = fig.add_subplot(inner[0])
            ax_cnt = fig.add_subplot(inner[1], sharex=ax_rel)

            ece_res = compute_ece(probs, labels, n_bins=n_bins)
            non_empty = ece_res.bin_counts > 0
            bar_color = "#2c7fb8" if row_idx == 1 else "#d95f02"

            ax_rel.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2)
            ax_rel.bar(
                centers[non_empty],
                ece_res.bin_accuracies[non_empty],
                width=width,
                color=bar_color,
                alpha=0.82,
                edgecolor="black",
                linewidth=0.5,
                label=f"ECE = {ece_res.ece:.4f}",
            )
            ax_rel.set_xlim(0.0, 1.0)
            ax_rel.set_ylim(0.0, 1.05)
            ax_rel.set_title(
                f"{LOSS_LABELS.get(loss, loss)} ({title_suffix})",
                fontsize=10.5,
                pad=6,
            )
            if col == 0:
                ax_rel.set_ylabel("Accuracy", fontsize=9.5)
            ax_rel.legend(loc="upper left", fontsize=8.5, framealpha=0.92)
            ax_rel.grid(alpha=0.25)
            ax_rel.tick_params(axis="x", labelbottom=False)

            ax_cnt.bar(
                centers[non_empty],
                ece_res.bin_counts[non_empty],
                width=width,
                color=bar_color,
                alpha=0.45,
                edgecolor="black",
                linewidth=0.4,
            )
            max_count = int(np.max(ece_res.bin_counts)) if non_empty.any() else 1
            ax_cnt.set_ylim(0.0, max_count * 1.42)
            ax_cnt.set_xlim(0.0, 1.0)
            ax_cnt.set_xlabel("Confidence", fontsize=9.5)
            if col == 0:
                ax_cnt.set_ylabel("Count", fontsize=9.0)
            ax_cnt.tick_params(axis="y", labelsize=8)
            ax_cnt.tick_params(axis="x", labelsize=8.5)
            ax_cnt.grid(axis="y", alpha=0.25)

            for x_pos, cnt in zip(
                centers[non_empty], ece_res.bin_counts[non_empty], strict=True
            ):
                ax_cnt.text(
                    x_pos,
                    cnt + max_count * 0.04,
                    str(int(cnt)),
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    rotation=90,
                )

    fig.suptitle(
        "Reliability Diagrams with Per-Bin Sample Counts (Pooled Across Seeds)",
        fontsize=12.5,
    )
    out_path = figures_dir / "reliability_diagrams.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved reliability diagram to %s.", out_path)
    return out_path


def plot_risk_coverage_curves(
    runs: list[tuple[Path, dict[str, Any]]],
    figures_dir: Path,
) -> Path:
    """Plot mean selective Risk-Coverage curves across seeds per loss."""
    by_loss: dict[str, list[tuple[np.ndarray, np.ndarray]]] = defaultdict(list)
    for run_dir, summary in runs:
        pred_file = run_dir / "test_predictions.npz"
        if not pred_file.is_file():
            continue
        data = np.load(pred_file)
        by_loss[summary["loss"]].append((data["calibrated_probs"], data["labels"]))

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    grid = np.linspace(0.1, 1.0, 100)

    for loss in sorted(by_loss.keys(), key=_loss_sort_key):
        interp_risks: list[np.ndarray] = []
        aurcs: list[float] = []
        for probs, labels in by_loss[loss]:
            rc = compute_risk_coverage(probs, labels)
            aurcs.append(rc.aurc)
            interp_risks.append(np.interp(grid, rc.coverages, rc.risks))

        mean_risk = np.mean(interp_risks, axis=0)
        mean_aurc = float(np.mean(aurcs))
        label = f"{LOSS_LABELS.get(loss, loss)} (AURC={mean_aurc:.4f})"
        ax.plot(grid, mean_risk, linewidth=2.0, label=label)
        if len(interp_risks) > 1:
            std_risk = np.std(interp_risks, axis=0, ddof=1)
            ax.fill_between(
                grid,
                np.clip(mean_risk - std_risk, 0.0, 1.0),
                np.clip(mean_risk + std_risk, 0.0, 1.0),
                alpha=0.15,
            )

    for cov in (0.8, 0.9, 1.0):
        ax.axvline(cov, color="gray", linestyle=":", linewidth=1.0, alpha=0.8)

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Selective Risk (Error Rate)")
    ax.set_title("Risk-Coverage Curves (Temperature-Scaled)")
    ax.set_xlim(0.1, 1.0)
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=9)

    out_path = figures_dir / "risk_coverage_curves.png"
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved Risk-Coverage curve to %s.", out_path)
    return out_path


def plot_high_conf_errors(
    runs: list[tuple[Path, dict[str, Any]]],
    figures_dir: Path,
    max_display: int = 8,
) -> Path:
    """Plot top highest-confidence misclassified test cases."""
    candidates: list[dict[str, Any]] = []
    for run_dir, summary in runs:
        err_file = run_dir / "high_conf_errors.npz"
        if not err_file.is_file():
            continue
        data = np.load(err_file)
        class_names = summary.get("class_names", [])
        for i in range(len(data["confidences"])):
            candidates.append(
                {
                    "image": data["images"][i],
                    "label": int(data["labels"][i]),
                    "pred": int(data["predictions"][i]),
                    "conf": float(data["confidences"][i]),
                    "loss": summary["loss"],
                    "seed": summary["seed"],
                    "class_names": class_names,
                }
            )

    candidates.sort(key=lambda item: -item["conf"])
    selected = candidates[:max_display]

    if not selected:
        fig, ax = plt.subplots(figsize=(6.0, 2.5))
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No misclassified test examples available.",
            ha="center",
            va="center",
            fontsize=12,
        )
        fig.suptitle("Top High-Confidence Misclassified Cases", fontsize=11.5)
        fig.tight_layout()
    else:
        n_cols = min(4, len(selected))
        n_rows = int(np.ceil(len(selected) / n_cols))
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=(3.3 * n_cols, 3.9 * n_rows),
            squeeze=False,
        )
        for idx, ax in enumerate(axes.flat):
            if idx >= len(selected):
                ax.axis("off")
                continue
            item = selected[idx]
            img = item["image"]
            if img.shape[0] == 1:
                display_img = img[0]
                cmap: str | None = "gray"
            else:
                display_img = np.transpose(img, (1, 2, 0))
                cmap = None
            display_img = (display_img - display_img.min()) / (
                display_img.max() - display_img.min() + 1e-8
            )
            ax.imshow(display_img, cmap=cmap)
            ax.set_xticks([])
            ax.set_yticks([])
            c_names = item["class_names"]
            true_str = (
                c_names[item["label"]]
                if item["label"] < len(c_names)
                else str(item["label"])
            )
            pred_str = (
                c_names[item["pred"]]
                if item["pred"] < len(c_names)
                else str(item["pred"])
            )
            ax.set_title(
                f"{LOSS_LABELS.get(item['loss'], item['loss'])} (s{item['seed']})\n"
                f"T:{true_str} | P:{pred_str} ({item['conf']:.2f})",
                fontsize=9.0,
                pad=8,
            )

        fig.suptitle("Top High-Confidence Misclassified Cases", fontsize=12.5, y=0.98)
        fig.subplots_adjust(
            left=0.03,
            right=0.97,
            bottom=0.03,
            top=0.87,
            hspace=0.45,
            wspace=0.14,
        )

    out_path = figures_dir / "high_conf_errors.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved high-confidence errors plot to %s.", out_path)
    return out_path


def summarize_and_plot(
    raw_dir: Path,
    output_dir: Path,
    n_bins: int = 15,
) -> dict[str, Path]:
    """Run full table aggregation and figure generation pipeline.

    Args:
        raw_dir: Directory containing per-run ``metrics.json`` artifacts.
        output_dir: Base output directory for ``tables/`` and ``figures/``.
        n_bins: Number of reliability diagram bins.

    Returns:
        Dictionary mapping output artifact names to written file paths.
    """
    runs = _discover_runs(Path(raw_dir))
    if not runs:
        raise ValueError(f"No metrics.json files found under {raw_dir}.")

    tables_dir = Path(output_dir) / "tables"
    figures_dir = Path(output_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    build_summary_tables(runs, tables_dir)
    build_efficiency_tables(runs, tables_dir)
    rel_path = plot_reliability_diagrams(runs, figures_dir, n_bins=n_bins)
    rc_path = plot_risk_coverage_curves(runs, figures_dir)
    err_path = plot_high_conf_errors(runs, figures_dir)

    return {
        "summary_csv": tables_dir / "summary_metrics.csv",
        "summary_md": tables_dir / "summary_metrics.md",
        "efficiency_csv": tables_dir / "efficiency_summary.csv",
        "efficiency_md": tables_dir / "efficiency_summary.md",
        "reliability_diagrams": rel_path,
        "risk_coverage_curves": rc_path,
        "high_conf_errors": err_path,
    }


def main(argv: list[str] | None = None) -> None:
    """Entry point for ``scripts/summarize_and_plot.py``."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args(argv)
    outputs = summarize_and_plot(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        n_bins=args.n_bins,
    )
    logger.info("Generated artifacts: %s", {k: str(v) for k, v in outputs.items()})


if __name__ == "__main__":
    main()
