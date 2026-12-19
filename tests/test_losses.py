"""Unit tests for CE, Focal, and BSCE-GRA loss functions and stop-gradient behavior."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from bsce_calibration.losses import BSCEGRALoss, CELoss, FocalLoss, build_loss


def test_bsce_gra_detach_vs_no_detach_gradients_differ() -> None:
    """Stop-gradient on the Brier weight must produce distinct parameter gradients."""
    torch.manual_seed(0)
    x = torch.randn(12, 8)
    targets = torch.randint(0, 4, (12,))

    model_detach = nn.Linear(8, 4)
    model_nodetach = nn.Linear(8, 4)
    model_nodetach.load_state_dict(model_detach.state_dict())

    loss_detach = BSCEGRALoss(gamma=3.0, norm=2.0, detach_weight=True)(
        model_detach(x), targets
    )
    loss_nodetach = BSCEGRALoss(gamma=3.0, norm=2.0, detach_weight=False)(
        model_nodetach(x), targets
    )

    # Forward values must match identically.
    assert torch.allclose(loss_detach, loss_nodetach, atol=1e-6)

    loss_detach.backward()
    loss_nodetach.backward()

    assert model_detach.weight.grad is not None
    assert model_nodetach.weight.grad is not None
    assert torch.isfinite(model_detach.weight.grad).all()
    assert torch.isfinite(model_nodetach.weight.grad).all()

    # Gradients MUST differ because detach_weight=False differentiates u_gBS(p, y).
    assert not torch.allclose(
        model_detach.weight.grad,
        model_nodetach.weight.grad,
        atol=1e-5,
    )
    assert not torch.allclose(
        model_detach.bias.grad,
        model_nodetach.bias.grad,
        atol=1e-5,
    )


def test_bsce_gra_gamma_zero_matches_ce() -> None:
    """With gamma=0, BSCE-GRA must reduce identically to standard cross-entropy."""
    torch.manual_seed(1)
    logits = torch.randn(10, 3, requires_grad=True)
    logits_ce = logits.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 3, (10,))

    l_bsce = BSCEGRALoss(gamma=0.0, norm=2.0, detach_weight=True)(logits, targets)
    l_ce = CELoss()(logits_ce, targets)
    assert torch.allclose(l_bsce, l_ce, atol=1e-6)

    l_bsce.backward()
    l_ce.backward()
    assert torch.allclose(logits.grad, logits_ce.grad, atol=1e-6)


@pytest.mark.parametrize("detach_weight", [True, False])
def test_bsce_gra_no_nan_on_extreme_logits(detach_weight: bool) -> None:
    """Extreme confident logits must not produce NaN loss or NaN gradients."""
    logits = torch.tensor(
        [[50.0, -50.0, -50.0], [-50.0, 50.0, -50.0], [0.0, 0.0, 0.0]],
        requires_grad=True,
    )
    targets = torch.tensor([0, 0, 2])
    loss = BSCEGRALoss(gamma=3.0, norm=2.0, detach_weight=detach_weight)(
        logits, targets
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()


def test_focal_loss_matches_ce_at_gamma_zero() -> None:
    """FocalLoss with gamma=0 must match standard Cross-Entropy."""
    torch.manual_seed(2)
    logits = torch.randn(8, 5)
    targets = torch.randint(0, 5, (8,))
    assert torch.allclose(
        FocalLoss(gamma=0.0)(logits, targets), CELoss()(logits, targets)
    )


def test_build_loss_variants_and_invalid() -> None:
    """build_loss returns configured modules and rejects unknown names."""
    assert isinstance(build_loss("ce"), CELoss)
    assert isinstance(build_loss("focal", gamma=2.0), FocalLoss)
    bsce_gra = build_loss("bsce_gra", gamma=3.0, norm=2.0)
    bsce_no = build_loss("bsce_no_detach", gamma=3.0, norm=2.0)
    assert isinstance(bsce_gra, BSCEGRALoss) and bsce_gra.detach_weight is True
    assert isinstance(bsce_no, BSCEGRALoss) and bsce_no.detach_weight is False

    with pytest.raises(ValueError, match="Unknown loss"):
        build_loss("unsupported_loss")
