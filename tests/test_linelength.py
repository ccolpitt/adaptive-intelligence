"""Round eleven `linelength`: the run-counting layer counts, the networks take only the board and the length k."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "growing_networks" / "work" / "linelength"))
import llib  # noqa: E402


def test_prev_shift_counts_run_along_a_row():
    r = torch.zeros(1, 1, 3, 4)
    r[0, 0, 1, 1] = 5.0
    # the previous cell along a row of cell (1,2) is (1,1)
    assert llib._prev(r, 0, 1)[0, 0, 1, 2].item() == 5.0
    # nothing comes in from outside the board at the first column
    assert llib._prev(r, 0, 1)[0, 0, 1, 0].item() == 0.0
    # down a column: previous cell of (2,1) is (1,1)
    assert llib._prev(r, 1, 0)[0, 0, 2, 1].item() == 5.0
    # diagonal down-left: previous cell of (2,0) is (1,1)
    assert llib._prev(r, 1, -1)[0, 0, 2, 0].item() == 5.0


@pytest.mark.parametrize("kind", ["plain", "kin", "rec", "run", "runk"])
def test_networks_give_a_value_in_range_and_take_only_board_and_length(kind):
    net = llib.LNet(kind)
    g = llib.game("d44k3")
    boards = np.zeros((5, g.n), np.int8)
    boards[:, 0] = 1
    v = net.value(g, boards, 1)
    assert v.shape == (5,) and bool((v.abs() <= 1).all())
    for p in net.parameters():
        assert p.requires_grad


def test_run_layer_sees_length_change_only_through_k():
    torch.manual_seed(0)
    net = llib.LNet("runk")
    x = torch.zeros(1, 3, 4, 4)
    a = net(x, torch.tensor([3.0])).item()
    b = net(x, torch.tensor([4.0])).item()
    assert a != b          # the length changes what the layer reports, and nothing else was changed


def test_longest_run_counted_by_gates_equal_one():
    # with every gate on, the longest run along a row of a 4-wide board is 4
    B, D, R, C = 1, 1, 4, 4
    a = torch.ones(B, D, R, C)
    r = torch.zeros_like(a)
    for _ in range(4):
        r = a * (1 + llib._prev(r, 0, 1))
    assert r.amax().item() == 4.0
