"""Unit tests for validation-only L-BFGS TemperatureScaler."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from bsce_calibration.calibration import TemperatureScaler


def test_temperature_scaling_preserves_argmax_and_reduces_nll() -> None:
    """Fitting T on overconfident logits lowers NLL without altering argmax or model."""
    torch.manual_seed(42)
    model = nn.Linear(4, 3)
    snapshot = {k: v.detach().clone() for k, v in model.state_dict().items()}

    # Construct deliberately overconfident logits so optimal T > 1.
    labels = torch.randint(0, 3, (200,))
    raw_logits = torch.randn(200, 3) * 4.0
    raw_logits[torch.arange(200), labels] += 2.5

    nll_before = float(F.cross_entropy(raw_logits, labels).item())
    preds_before = raw_logits.argmax(dim=1)

    scaler = TemperatureScaler(init_temperature=1.0)
    learned_t = scaler.fit(raw_logits, labels, max_iter=50, lr=0.05)

    with torch.no_grad():
        scaled_logits = scaler(raw_logits)
        nll_after = float(F.cross_entropy(scaled_logits, labels).item())
        preds_after = scaled_logits.argmax(dim=1)

    assert learned_t > 0.0
    assert nll_after <= nll_before + 1e-7
    assert torch.equal(preds_before, preds_after)

    # Confirm classifier weights remain completely untouched.
    for key, param in model.state_dict().items():
        assert torch.equal(param, snapshot[key])


def test_temperature_scaling_underconfident_and_scalar_param() -> None:
    """Only a single scalar parameter exists and works for underconfident logits."""
    torch.manual_seed(7)
    params = list(TemperatureScaler().parameters())
    assert len(params) == 1
    assert params[0].numel() == 1

    labels = torch.randint(0, 2, (120,))
    underconf_logits = torch.zeros(120, 2)
    underconf_logits[torch.arange(120), labels] = 0.4
    underconf_logits[torch.arange(120), 1 - labels] = -0.4

    nll_before = float(F.cross_entropy(underconf_logits, labels).item())
    scaler = TemperatureScaler()
    learned_t = scaler.fit(underconf_logits, labels, max_iter=50, lr=0.05)
    with torch.no_grad():
        scaled = scaler(underconf_logits)
        nll_after = float(F.cross_entropy(scaled, labels).item())

    assert 0.0 < learned_t < 1.0
    assert nll_after < nll_before
    assert torch.equal(underconf_logits.argmax(dim=1), scaled.argmax(dim=1))
