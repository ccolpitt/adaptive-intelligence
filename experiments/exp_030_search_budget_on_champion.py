"""exp-030: what does thinking buy the champion at 50, 200 and 800 positions?

A measurement, no training. Registers the hypothesis, nothing else. The scores
are produced by swarm/agents/verdict/measure.py (configs pv50, pv200, pv800),
which uses the ladder, the champion's own two heads to guide the search, and
the most-visited move. Run:  python experiments/exp_030_search_budget_on_champion.py
"""
from _common import DECISION_CRITERIA, Store, register_once

EXPERIMENT_ID = "exp-030-search-budget-on-champion"

HYPOTHESIS = f"""\
CONTEXT: The task is to win Connect 4, scored by connect4-benchmark@v1: 168
games against perfect-play opponents searching 1 to 6 moves deep, averaged.
The champion connect4-L5-pol-00190 (two-headed network: a move head and a value
head, trained in exp-028 and exp-029) scores 0.705 reading each position once,
with no search. Its recorded score with a 200-position search was 0.589 in
exp-029, but that figure came from a measurement path that fed the move head's
scores to the search as if they were position values and chose the move with
the highest backed-up value, and from search code that billed repeat visits to
terminal positions (R-008). One measurement on 2026-12-12 with the current code
and the correct path (both heads guide the search, most-visited move played)
gave 0.815 at 200 positions. That 200-position point was measured BEFORE this
registration; the 50 and 800 points were not.

HYPOTHESIS: if the champion is allowed to search before each move, with the
budget raised from 0 (no search) to 50, to 200, to 800 distinct positions per
move, and nothing else changes (same network, same ladder, same search rule,
no noise), then the ladder score rises with each step, because the value head
is accurate on positions near the end of a game and each extra position lets
the search reach tactics the move head's single look misses.

PREDICTION: score at 50 positions >= 0.755 (at least 0.05 above 0.705);
score at 200 positions >= 0.78 (the single prior measurement was 0.815); score
at 800 positions >= score at 200 positions + 0.03. If the 800-position score
is within 0.03 of the 200-position score, extra thinking has stopped paying at
this network's quality, which means the remaining weakness is in the network's
judgement and not in how little it looks. Mean positions examined per move
must be <= the declared budget (checked, not assumed).

{DECISION_CRITERIA}
Single policy, deterministic benchmark, one run per budget: differences under
0.09 between two budgets cannot be told from noise and are recorded as
inconclusive for that comparison."""

if __name__ == "__main__":
    store = Store("store")
    register_once(
        store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes=("search budget at scoring time 0 -> 50, 200, 800 distinct "
                 "positions per move; selection rule: most-visited; guided by "
                 "both heads; no training; no other change"),
        conditions={"task_ref": "connect4@v2", "benchmark_ref": "connect4-benchmark@v1",
                    "config": {"policy": "connect4-L5-pol-00190", "budgets": [50, 200, 800],
                               "select_by": "visits", "dirichlet_noise": 0.0,
                               "evaluator": "PolicyValueEvaluator"},
                    "seed": 0},
        prior_art=["exp-029-two-heads-extended"],
        tags=["measurement", "search-budget", "lineage-5"],
    )
    print("registered", EXPERIMENT_ID)
