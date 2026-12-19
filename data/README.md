# Data Documentation (MedMNIST v2)

This project evaluates model calibration and selective prediction on **MedMNIST v2** benchmark datasets (`size=64`). No raw dataset files are committed to Git.

## Supported Datasets

| Dataset | Task | Channels | Classes | Default Size | Official Source |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `pneumoniamnist` | Pediatric chest X-ray binary classification (normal vs. pneumonia) | 1 (grayscale) | 2 | 64×64 | MedMNIST v2 |
| `dermamnist` | Multi-class dermatoscopy skin lesion classification | 3 (RGB) | 7 | 64×64 | MedMNIST v2 |
| `synthetic` | Offline deterministic synthetic images (unit/smoke tests only) | configurable | configurable | configurable | Generated in memory |

## Data Provenance & Licensing

- **MedMNIST v2**: Yang et al., *"MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification"*, Scientific Data (2023).
- **MedMNIST package & metadata**: Distributed under the Apache 2.0 license (`https://github.com/MedMNIST/MedMNIST`).
- **Underlying image licenses**:
  - **PneumoniaMNIST** originates from pediatric chest X-ray images (Kermany et al., Cell 2018), released under **CC BY 4.0**.
  - **DermaMNIST** originates from the HAM10000 multi-source dermatoscopic lesion dataset (Tschandl et al., Scientific Data 2018), released under **CC BY-NC 4.0** (non-commercial research and educational use).

Please verify compliance with each upstream dataset's license before redistributing data or trained weights.

## Official Splits & Anti-Leakage Rules

This codebase strictly enforces the official MedMNIST v2 `train` / `val` / `test` splits:

1. **Training split (`split="train"`)**: Used exclusively for gradient updates and light data augmentation (random horizontal flip and random crop with padding).
2. **Validation split (`split="val"`)**: Used for checkpoint selection (lowest validation cross-entropy), optional early stopping, and post-hoc temperature scaling (`TemperatureScaler.fit`). No augmentation is applied.
3. **Test split (`split="test"`)**: Strictly held out until the final evaluation step after checkpoint selection and temperature fitting are complete. No augmentation is applied, and the test set never participates in training, hyperparameter selection, early stopping, or temperature optimization.

When running on Google Colab or locally, downloaded `.npz` files are stored in `data/medmnist/` (gitignored).
