"""connect4-benchmark@v2 (fresh openings), a new file next to version 1.

Version 1 is not edited. These tests pin what version 2 promises: its fresh
openings are disjoint from version 1's, its standard part reproduces the
version 1 score digit for digit, and a policy is scored the same way twice."""

import numpy as np

from harness.agents.policy_value import PolicyValueConfig, PolicyValueTrainer
from harness.tasks.connect4_ladder import SolverLadderBenchmark, _fixed_openings
from harness.tasks.connect4_ladder_v2 import FRESH_THREE_MOVE, FreshOpeningsLadderBenchmark


def small_q():
    cfg = PolicyValueConfig(seed=5, search_budget=4, channels=8, hidden=16, conv_layers=2, batch_size=16)
    return PolicyValueTrainer(6, 7, 7, cfg).q_function()


def test_the_groups_are_what_the_definition_says():
    b = FreshOpeningsLadderBenchmark()
    assert (len(b.standard), len(b.fresh_two), len(b.fresh_three)) == (14, 42, 78)
    assert b.standard == _fixed_openings()
    assert not set(b.fresh) & set(b.standard)
    assert len(set(b.fresh)) == 120
    assert all(len(o) == 2 for o in b.fresh_two) and all(len(o) == 3 for o in b.fresh_three)
    assert len(FRESH_THREE_MOVE) == 78
    assert b.fresh_games_total == 1440 and b.games_total == 1608
    assert b.ref == "connect4-benchmark@v2"


def test_the_standard_part_equals_the_version_1_score_and_the_score_is_repeatable():
    q = small_q()
    v1 = SolverLadderBenchmark(1, 2).score(q)
    b = FreshOpeningsLadderBenchmark(1, 2)
    r = b.score(q)
    assert r.detail["standard_score"] == v1.score
    assert r.detail["standard_per_rung"] == v1.detail["per_rung"]
    again = b.score(q)
    assert again.score == r.score and again.detail == r.detail
    # the headline is the mean over the fresh games and the per-opening list agrees
    assert abs(np.mean(r.detail["per_opening_fresh"]) - r.detail["fresh_two_move_score"] * 42 / 120
               - r.detail["fresh_three_move_score"] * 78 / 120) < 1e-3
    assert r.detail["games_total"] == 2 * 120 * 2
