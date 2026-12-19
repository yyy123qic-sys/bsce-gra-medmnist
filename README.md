# BSCE-GRA Reproduction on MedMNIST

A clean, modern Python (`src/`-layout) reproduction of:

> **Uncertainty Weighted Gradients for Model Calibration** (CVPR 2025)
> Jinxu Lin et al. — Official repository: <https://github.com/Jinxu-Lin/BSCE-GRA>

This project adapts the **BSCE-GRA** gradient-weighted calibration loss to **MedMNIST v2** medical image classification (`PneumoniaMNIST` and `DermaMNIST`, `size=64`), evaluating both **probability calibration** (NLL, Brier Score, ECE) and **selective prediction** (Risk-Coverage curves, AURC, risk at 80%/90%/100% coverage) with and without post-hoc **Temperature Scaling**.

## Repository Structure

```text
bsce-gra-medmnist/
├── .github/workflows/ci.yml      # ruff check, ruff format --check, pytest -q
├── configs/
│   ├── smoke.yaml                # 1-epoch synthetic smoke test config
│   └── pneumonia_resnet18.yaml   # Formal Colab 3-seed experiment config
├── data/README.md                # MedMNIST provenance, licenses, anti-leakage rules
├── notebooks/colab_runner.ipynb  # Minimal Google Colab T4 runner
├── scripts/
│   ├── train.py                  # Single-run CLI trainer
│   ├── run_all_experiments.py    # 4 losses x 3 seeds runner with resume checkpoints
│   └── summarize_and_plot.py     # Mean±std summary table & calibration/risk plots
├── src/bsce_calibration/
│   ├── config.py                 # Dataclass configs + YAML loader/validator
│   ├── seed.py                   # Python/NumPy/PyTorch/CUDA seeding
│   ├── data.py                   # MedMNIST v2 & synthetic DataLoaders
│   ├── losses.py                 # CE, FocalLoss, BSCEGRALoss (detach_weight switch)
│   ├── models.py                 # Channel-adapted ResNet-18 + parameter stats
│   ├── calibration.py            # Validation-only L-BFGS TemperatureScaler
│   ├── metrics.py                # Acc, AUROC, Macro-F1, NLL, Brier, ECE, AURC
│   └── trainer.py                # Unified training, val TS, test evaluation, I/O
├── tests/                        # Fast offline unit & smoke tests (synthetic tensors)
├── LICENSE                       # MIT License
└── pyproject.toml                # hatchling build, ruff (88 cols), pytest config
```

## Development Strategy

1. **Local lightweight laptop (8 GB RAM, CPU-only)**: Edit code, run `ruff` and offline `pytest` unit/smoke tests inside `.venv` with CPU-only PyTorch.
2. **Google Colab free T4 GPU**: Run the formal 4-loss × 3-seed experiment matrix via `notebooks/colab_runner.ipynb`, writing checkpoints and raw outputs directly to Google Drive.

## Local Setup (CPU-Only)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
```

Verify code quality and offline tests:

```powershell
ruff check .
ruff format --check .
pytest -q
```

## Experiment Matrix

`scripts/run_all_experiments.py` runs four loss settings across three seeds (`[42, 43, 44]`):

| Setting | Description | Stop-gradient (`detach_weight`) |
| :--- | :--- | :---: |
| `ce` | Standard Cross-Entropy | N/A |
| `focal` | Multi-class Focal Loss ($\gamma = 3.0$) | No |
| `bsce_gra` | Generalized Brier-weighted CE (CVPR 2025) | `True` |
| `bsce_no_detach` | Ablation without stop-gradient on Brier weight | `False` |

### CLI Usage

```bash
# Single run
python scripts/train.py --config configs/smoke.yaml --loss bsce_gra --seed 42 --output-dir results/raw/smoke

# Full 4 x 3 benchmark with disconnect-safe resume
python scripts/run_all_experiments.py --config configs/pneumonia_resnet18.yaml --output-dir results/raw

# Aggregate mean±std tables and generate figures
python scripts/summarize_and_plot.py --raw-dir results/raw --output-dir results
```

## Strict Anti-Leakage Protocol

- Official MedMNIST `train`, `val`, and `test` splits are kept strictly separate.
- Best checkpoint selection (lowest validation CE loss) and early stopping use **only `val`**.
- `TemperatureScaler` optimizes scalar temperature $T > 0$ using L-BFGS to minimize NLL **only on `val` logits**.
- `test` is evaluated once after checkpoint selection and temperature fitting are complete.

## Citation

If you use this reproduction, please cite the original BSCE-GRA paper and MedMNIST v2:

```bibtex
@inproceedings{lin2025bscegra,
  title     = {Uncertainty Weighted Gradients for Model Calibration},
  author    = {Lin, Jinxu and others},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2025}
}
```
