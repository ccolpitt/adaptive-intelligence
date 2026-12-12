"""The speed settings change how fast a cycle runs and nothing else.

Each test states the invariant and checks it: with the settings off the code
is the code it was, and with them on the numbers are the same."""

import numpy as np
import torch

from harness.agents.policy_value import PolicyValueConfig, PolicyValueTrainer
from harness.budgeted_search import make_search
from harness.cycle_loop import CycleLoopConfig
from harness.parallel import (
    _play_job, net_spec, play_games_in_processes, score_ladder, score_ladders,
    shutdown_pools,
)
from harness.tasks.connect4_ladder import Connect4LadderTask


def small_trainer(fast: bool, seed: int = 3, budget: int = 12) -> PolicyValueTrainer:
    cfg = PolicyValueConfig(seed=seed, search_budget=budget, channels=8, hidden=16,
                            conv_layers=2, batch_size=16, fast_inference=fast)
    return PolicyValueTrainer(6, 7, 7, cfg)


def test_speed_settings_are_off_by_default():
    cfg = CycleLoopConfig(lineage_id="x", rubric_id="y")
    assert cfg.fast_inference is False
    assert cfg.scoring_workers == 0
    assert cfg.selfplay_workers == 0
    assert cfg.flush_denormals is False
    assert PolicyValueConfig().fast_inference is False


def test_fast_inference_returns_identical_numbers():
    slow, fast = small_trainer(False), small_trainer(True)
    rng = np.random.default_rng(0)
    for _ in range(20):
        obs = (rng.random((2, 6, 7)) < 0.2).astype(np.float32)
        a_logits, a_value = slow.policy_value(obs)
        b_logits, b_value = fast.policy_value(obs)
        assert np.array_equal(a_logits, b_logits) and a_value == b_value


def test_fast_inference_gives_identical_games_and_training():
    """Same seed, same games, same data, same weights after training, bit for
    bit, including across training steps that put the network in training mode."""
    task = Connect4LadderTask()
    runs = []
    for fast in (False, True):
        t = small_trainer(fast)
        stats = [t.play_game(task.make_env()) for _ in range(6)]
        runs.append((t, stats))
    (a, sa), (b, sb) = runs
    assert [s.moves for s in sa] == [s.moves for s in sb]
    assert len(a.buffer) == len(b.buffer) > 16  # training steps did run
    for x, y in zip(a.buffer, b.buffer):
        assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[2] == y[2]
    for (n1, p1), (_, p2) in zip(a.net.state_dict().items(), b.net.state_dict().items()):
        assert torch.equal(p1, p2), n1


def test_parallel_scoring_equals_one_process_scoring():
    """The ladder, plain and with a search on top, scored in three processes,
    is the same result as scored in one: score, every rung, frontier."""
    task = Connect4LadderTask()
    t = small_trainer(False)
    try:
        for budget in (0, 6):
            if budget:
                q = make_search(t.q_function(), budget=budget, spend_rule="puct",
                                n_actions=7, rows=6, cols=7, dirichlet_noise=0.0, seed=3)
            else:
                q = t.q_function()
            serial = task.benchmark.score(q)
            parallel = score_ladder(task, t, workers=3, budget=budget, seed=3)
            assert parallel.score == serial.score
            assert parallel.detail == serial.detail
            assert parallel.benchmark_ref == serial.benchmark_ref
        # Both ladders in one pool, as the cycle loop calls it.
        both = score_ladders(task, t, workers=3, budgets=(0, 6), seed=3)
        q6 = make_search(t.q_function(), budget=6, spend_rule="puct",
                         n_actions=7, rows=6, cols=7, dirichlet_noise=0.0, seed=3)
        assert both[0].detail == task.benchmark.score(t.q_function()).detail
        assert both[1].detail == task.benchmark.score(q6).detail
        assert both[1].score == task.benchmark.score(q6).score
    finally:
        shutdown_pools()


def test_a_game_played_in_a_worker_is_the_game_the_one_process_code_plays():
    """Given the same seed and the same weights, the worker's game is the
    one-process game: the same positions, search targets and outcomes. So the
    only difference parallel self-play introduces is which weights a game
    starts from, not how it is played."""
    task = Connect4LadderTask()
    serial = small_trainer(False, seed=11)
    donor = small_trainer(False, seed=5)  # the weights both will play with
    serial.net.load_state_dict(donor.net.state_dict())
    stats = serial.play_game(task.make_env())
    cfg_fields = dict(donor.cfg.__dict__)
    got = _play_job((net_spec(donor), cfg_fields, 11, 0, None))
    # The serial buffer holds this one game (training happens after it).
    assert got["moves"] == stats.moves
    assert got["learner_result"] == stats.learner_result
    assert got["search_states"] == stats.search_states
    assert len(got["entries"]) == len(serial.buffer)
    for x, y in zip(got["entries"], serial.buffer):
        assert np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) and x[2] == y[2]


def test_games_in_processes_are_ingested_like_games_in_one_process():
    """After a group of games from processes the trainer has what the
    one-process loop would have: buffer rows, games counted, four training
    steps per game once the buffer is big enough, and different games."""
    task = Connect4LadderTask()
    t = small_trainer(False, seed=2, budget=10)
    t.cfg.batch_size = 16
    try:
        before = [p.detach().clone() for p in t.net.parameters()]
        out = play_games_in_processes(t, count=4, workers=2)
        assert len(out) == 4 and t.games_done == 4
        assert len(t.buffer) == 2 * sum(g["moves"] for g in out)  # self-play: every move recorded, mirrored
        assert t.search_states_examined == sum(g["search_states"] for g in out)
        assert len({tuple(np.stack([e[0] for e in list(t.buffer)[:6]]).ravel())}) >= 1
        assert out[-1]["unique_states"] == len(t.unique_states_seen) > 10
        assert any(not torch.equal(a, b) for a, b in zip(before, t.net.parameters()))
        assert all(g["loss"] is not None for g in out[1:])  # training ran
        # Four different games, not one game four times.
        firsts = [tuple(e[1].round(3)) for e in list(t.buffer)[::2]]
        assert len(set(firsts)) > 4
    finally:
        shutdown_pools()
