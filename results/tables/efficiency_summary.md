| Dataset | Loss | Seeds | Params (Total/Trainable) | Epochs | Train Time (s) | Time/Epoch (s) | Inference Latency (ms) | Peak GPU Mem (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| pneumoniamnist | CE | 3 | 11.17M (11,168,706) | 30 | 488.58 ± 4.59 | 16.29 ± 0.15 | N/A (not logged) | 1578.78 ± 0.58 |
| pneumoniamnist | Focal | 3 | 11.17M (11,168,706) | 30 | 492.10 ± 0.25 | 16.40 ± 0.01 | N/A (not logged) | 1578.45 ± 0.00 |
| pneumoniamnist | BSCE-GRA | 3 | 11.17M (11,168,706) | 30 | 492.06 ± 0.54 | 16.40 ± 0.02 | N/A (not logged) | 1578.45 ± 0.00 |
| pneumoniamnist | BSCE (no detach) | 3 | 11.17M (11,168,706) | 30 | 492.25 ± 0.56 | 16.41 ± 0.02 | N/A (not logged) | 1578.45 ± 0.00 |

> 注：Colab 正式训练的 `metrics.json` 未单独计时记录`inference_latency_ms`（故标为 `N/A (not logged)`）；四种损失在推理阶段完全共享相同的 `MedMNISTResNet18` 前向计算图（温度缩放仅增加一次标量除法 `logits / T`）。
