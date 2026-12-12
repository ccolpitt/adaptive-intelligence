"""The "score with thinking" path for a two-headed policy (exp-032).

The invariant: a search of a two-headed network is guided by the head that
judges positions, and plays the move it visited most. The defect this guards
against (verdict, D-1): the loop gave the move head's scores to a search that
treats them as position values and plays the best backed-up value, so the
champion scored 0.589 "with thinking" where it scores 0.815 with a correct
search. Every test here fails on that old path."""

import numpy as np

from harness.agents.policy_value import PolicyValueConfig, PolicyValueTrainer
from harness.budgeted_search import (
    BudgetedSearch, PerfectConnect4Model, PolicyValueEvaluator, SearchConfig,
    make_two_head_search,
)
from harness.cycle_loop import CycleLoopConfig, _thinking_player
from harness.tasks.connect4 import Connect4Env


def small_trainer(seed: int = 5) -> PolicyValueTrainer:
    cfg = PolicyValueConfig(seed=seed, search_budget=12, channels=8, hidden=16,
                            conv_layers=2, batch_size=16)
    return PolicyValueTrainer(6, 7, 7, cfg)


def some_positions(count: int = 12, seed: int = 0):
    """Real positions from random play, so the search sees legal boards."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        env = Connect4Env()
        obs = env.reset()
        for _ in range(int(rng.integers(2, 14))):
            result = env.step(int(rng.choice(env.legal_actions())))
            if result.done:
                break
            obs = result.next_obs
        out.append(obs)
    return out


def test_the_setting_is_off_by_default():
    assert CycleLoopConfig(lineage_id="x", rubric_id="y").two_head_search is False


def test_the_fixed_path_is_the_search_the_learner_trains_with():
    """Hand-build the search from its parts and compare on real positions.
    The fixed path must give the same numbers and the same chosen move."""
    t = small_trainer()
    cfg = CycleLoopConfig(lineage_id="x", rubric_id="y", two_head_search=True)
    fixed = _thinking_player(cfg, "policy-value", t.policy_value, t.q_function(),
                             30, 7, 6, 7, seed=0)
    by_hand = BudgetedSearch(PolicyValueEvaluator(t.policy_value, 7),
                             PerfectConnect4Model(6, 7),
                             SearchConfig(node_budget=30, dirichlet_noise=0.0,
                                          select_by="visits", seed=0))
    assert fixed.cfg.select_by == "visits"
    for obs in some_positions():
        assert np.array_equal(fixed(obs), by_hand(obs))
        assert int(np.argmax(fixed(obs))) == int(np.argmax(by_hand(obs)))


def test_the_old_path_is_a_different_search():
    """With the setting off, the loop still builds the old search (so recorded
    runs reproduce), and that search is NOT the two-headed one: it reads the
    move head as values. On a network whose heads disagree the two choose
    different moves somewhere. This is the test that fails if the new path
    silently falls back to the old one."""
    t = small_trainer()
    old_cfg = CycleLoopConfig(lineage_id="x", rubric_id="y")
    new_cfg = CycleLoopConfig(lineage_id="x", rubric_id="y", two_head_search=True)
    old = _thinking_player(old_cfg, "policy-value", t.policy_value, t.q_function(),
                           30, 7, 6, 7, seed=0)
    new = _thinking_player(new_cfg, "policy-value", t.policy_value, t.q_function(),
                           30, 7, 6, 7, seed=0)
    assert old.cfg.select_by == "value"
    assert new.cfg.select_by == "visits"
    assert type(old.evaluator).__name__ == "QNetEvaluator"
    assert type(new.evaluator).__name__ == "PolicyValueEvaluator"
    positions = some_positions(20)
    differ = sum(int(np.argmax(old(o))) != int(np.argmax(new(o))) for o in positions)
    assert differ > 0


def test_the_match_keeps_its_old_selection_rule_when_off():
    """The old head-to-head picked by visits and the old score picked by
    value; with the setting off both stay exactly that."""
    t = small_trainer()
    cfg = CycleLoopConfig(lineage_id="x", rubric_id="y")
    match = _thinking_player(cfg, "policy-value", t.policy_value, t.q_function(),
                             30, 7, 6, 7, seed=0, legacy_select_by="visits")
    score = _thinking_player(cfg, "policy-value", t.policy_value, t.q_function(),
                             30, 7, 6, 7, seed=0)
    assert match.cfg.select_by == "visits"
    assert score.cfg.select_by == "value"


def test_a_one_headed_learner_is_untouched_by_the_setting():
    cfg = CycleLoopConfig(lineage_id="x", rubric_id="y", two_head_search=True)
    q = lambda obs: np.zeros(7)
    player = _thinking_player(cfg, "dqn", None, q, 10, 7, 6, 7, seed=0)
    assert type(player.evaluator).__name__ == "QNetEvaluator"
    assert player.cfg.select_by == "value"


def test_parallel_scoring_with_the_fix_equals_one_process():
    """Spread over processes, the fixed search scores the same, number for
    number, as in one process."""
    from harness.parallel import score_ladder, shutdown_pools
    from harness.tasks.connect4_ladder import Connect4LadderTask

    task = Connect4LadderTask()
    t = small_trainer()
    cfg = CycleLoopConfig(lineage_id="x", rubric_id="y", two_head_search=True)
    one = task.benchmark.score(_thinking_player(
        cfg, "policy-value", t.policy_value, t.q_function(), 6, 7, 6, 7, seed=3))
    try:
        many = score_ladder(task, t, workers=2, budget=6, seed=3, two_head=True)
    finally:
        shutdown_pools()
    assert one.score == many.score
    assert one.detail["per_rung"] == many.detail["per_rung"]
