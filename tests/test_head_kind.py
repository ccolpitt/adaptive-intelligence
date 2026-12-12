"""The 1x1-convolution head variant: same interface, off by default."""
import numpy as np
import torch

from harness.agents.policy_value import (PolicyValueConfig, PolicyValueNet,
                                         PolicyValueTrainer)


def test_dense_is_default_and_unchanged():
    assert PolicyValueConfig().head_kind == "dense"
    torch.manual_seed(0)
    a = PolicyValueNet(6, 7, 7)
    assert hasattr(a, "policy_fc") and not hasattr(a, "policy_conv")


def test_conv1x1_shapes_and_fewer_parameters():
    dense = PolicyValueNet(6, 7, 7)
    conv = PolicyValueNet(6, 7, 7, head_kind="conv1x1")
    x = torch.randn(5, 2, 6, 7)
    conv.eval()
    logits, value = conv(x)
    assert logits.shape == (5, 7) and value.shape == (5,)
    assert float(value.abs().max()) <= 1.0
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(conv) < n(dense) / 2


def test_conv1x1_trains_and_scripts():
    cfg = PolicyValueConfig(seed=1, head_kind="conv1x1", search_budget=8,
                            train_steps_per_game=2, batch_size=8)
    tr = PolicyValueTrainer(6, 7, 7, cfg)
    assert tr.net.head_kind == "conv1x1"
    scripted = tr.scripted()
    out = scripted(torch.zeros(1, 2, 6, 7))
    assert out[0].shape == (1, 7)


def test_conv1x1_spec_roundtrips_for_workers():
    from harness.parallel import _build_pv, net_spec
    cfg = PolicyValueConfig(seed=1, head_kind="conv1x1")
    tr = PolicyValueTrainer(6, 7, 7, cfg)
    pv = _build_pv(net_spec(tr))
    logits, value = pv(np.zeros((2, 6, 7), dtype=np.float32))
    assert logits.shape == (7,)
    tr.net.eval()
    with torch.no_grad():
        ref, _ = tr.net(torch.zeros(1, 2, 6, 7))
    assert np.allclose(ref.squeeze(0).numpy(), logits, atol=1e-5)
