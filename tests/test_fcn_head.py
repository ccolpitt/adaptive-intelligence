"""The fully convolutional head (head_kind="fcn") serves any board size with the same weights."""
import numpy as np
import torch

from harness.agents.policy_value import PolicyValueConfig, PolicyValueNet, PolicyValueTrainer
from harness.budgeted_search import PerfectConnect4Model


def test_same_weights_two_board_sizes():
    net = PolicyValueNet(6, 7, 7, channels=16, hidden=16, head_kind="fcn").eval()
    for rows, cols in ((4, 4), (6, 7), (5, 9)):
        logits, value = net(torch.zeros(3, 2, rows, cols))
        assert logits.shape == (3, cols) and value.shape == (3,)
        assert float(value.abs().max()) <= 1.0


def test_no_weight_depends_on_board_size():
    a = PolicyValueNet(4, 4, 4, channels=16, hidden=16, head_kind="fcn")
    b = PolicyValueNet(6, 7, 7, channels=16, hidden=16, head_kind="fcn")
    assert {k: v.shape for k, v in a.state_dict().items()} == {k: v.shape for k, v in b.state_dict().items()}
    b.load_state_dict(a.state_dict())


def test_dense_default_unchanged():
    net = PolicyValueNet(6, 7, 7, channels=8, hidden=8)
    assert net.head_kind == "dense" and hasattr(net, "policy_fc")


def test_connect_three_rules_in_search_model():
    model = PerfectConnect4Model(4, 4, connect_n=3)
    board = np.zeros((4, 4), dtype=np.int8)
    board[3, 0] = board[3, 1] = 1                      # mover has two in the bottom row
    t = model.apply((board, 1), 2)                     # third in a row wins when n = 3
    assert t.done and t.reward == 1.0
    t4 = PerfectConnect4Model(4, 4, connect_n=4).apply((board, 1), 2)
    assert not t4.done


def test_trainer_plays_a_small_game_game():
    from harness.tasks.connect4 import Connect4Env
    cfg = PolicyValueConfig(seed=0, head_kind="fcn", channels=8, hidden=8, search_budget=8,
                            connect_n=3, batch_size=8)
    tr = PolicyValueTrainer(4, 4, 4, cfg)
    stats = tr.play_game(Connect4Env(rows=4, cols=4, connect_n=3))
    assert stats.moves <= 16 and len(tr.buffer) > 0
