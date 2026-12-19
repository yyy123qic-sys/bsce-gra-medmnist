"""Post-hoc temperature scaling fitted strictly on validation logits.

Reference:
    C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger,
    "On Calibration of Modern Neural Networks", ICML 2017.
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class TemperatureScaler(nn.Module):
    """Scalar temperature scaling module minimizing validation NLL via L-BFGS.

    Parameterizes ``T = exp(log_temperature)`` so that ``T > 0`` is strictly
    enforced. Because dividing logits by a positive scalar is strictly monotonic,
    predicted class ``argmax`` values are mathematically invariant.

    Args:
        init_temperature: Initial positive scalar temperature (default: ``1.0``).
    """

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        if init_temperature <= 0.0:
            raise ValueError(f"init_temperature must be > 0.0, got {init_temperature}.")
        init_log_t = torch.log(torch.tensor([float(init_temperature)]))
        self.log_temperature = nn.Parameter(init_log_t)

    @property
    def temperature(self) -> torch.Tensor:
        """Return the strictly positive scalar temperature tensor ``T``."""
        return torch.exp(self.log_temperature)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale raw logits by the learned positive scalar temperature.

        Args:
            logits: Raw model logits of shape ``(N, C)``.

        Returns:
            Temperature-scaled logits of shape ``(N, C)``.
        """
        return logits / self.temperature

    def fit(
        self,
        val_logits: torch.Tensor,
        val_labels: torch.Tensor,
        max_iter: int = 50,
        lr: float = 0.01,
    ) -> float:
        """Fit the scalar temperature ``T`` on validation logits and labels.

        Optimizes ``log_temperature`` using L-BFGS to minimize Negative
        Log-Likelihood (Cross-Entropy) strictly on the validation set. If
        optimization fails to improve NLL or yields non-finite values, resets
        ``T`` to ``1.0`` to guarantee ``NLL_after <= NLL_before``.

        Args:
            val_logits: Validation logits of shape ``(N, C)``.
            val_labels: Validation ground-truth labels of shape ``(N,)`` or ``(N, 1)``.
            max_iter: Maximum number of L-BFGS iterations.
            lr: L-BFGS step size.

        Returns:
            Learned scalar temperature value as a Python ``float``.
        """
        if val_logits.ndim != 2:
            raise ValueError(
                f"Expected 2-D val_logits of shape (N, C), got {val_logits.shape}."
            )
        labels = val_labels.detach().view(-1).long()
        logits = val_logits.detach().float()
        if logits.shape[0] != labels.shape[0]:
            raise ValueError(
                f"Shape mismatch: val_logits has {logits.shape[0]} rows, "
                f"val_labels has {labels.shape[0]} elements."
            )

        self.to(logits.device)
        with torch.no_grad():
            self.log_temperature.zero_()
            nll_before = float(F.cross_entropy(logits, labels).item())

        optimizer = torch.optim.LBFGS(
            [self.log_temperature],
            lr=lr,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = F.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss

        try:
            optimizer.step(closure)
        except RuntimeError as exc:
            logger.warning(
                "L-BFGS temperature scaling failed (%s); keeping T=1.0.", exc
            )
            with torch.no_grad():
                self.log_temperature.zero_()
            return 1.0

        with torch.no_grad():
            temp_val = float(self.temperature.item())
            nll_after = float(F.cross_entropy(self.forward(logits), labels).item())
            if (
                not torch.isfinite(self.log_temperature).all()
                or not (0.0 < temp_val < 1e4)
                or nll_after > nll_before
            ):
                logger.info(
                    "Temperature scaling reverted to T=1.0 "
                    "(candidate T=%.4f, NLL %.6f -> %.6f).",
                    temp_val,
                    nll_before,
                    nll_after,
                )
                self.log_temperature.zero_()
                return 1.0

        logger.info(
            "Temperature scaling fitted on val set: T=%.4f (NLL %.6f -> %.6f).",
            temp_val,
            nll_before,
            nll_after,
        )
        return temp_val
