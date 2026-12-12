"""exp-032: the loop's "score with thinking" path for a two-headed policy.

A behaviour change, behind CycleLoopConfig.two_head_search (off by default, so
every recorded run still reproduces). Registers the hypothesis; the
measurement is swarm/agents/connect-four/prove_two_head_fix.py.

Run:  python experiments/exp_032_two_head_thinking_path.py
"""

from _common import Store, register_once

from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-032-two-head-thinking-path"

HYPOTHESIS = """\
CONTEXT: swarm/verdict found that harness/cycle_loop.py scores a two-headed
policy "with thinking" (eval_budget) and plays the thinking head-to-head
(h2h_budget) through make_search(trainer.q_function(), ...). For a policy-value
learner q_function() is the MOVE head's scores. make_search treats them as
position values and, by default, plays the move with the best backed-up value.
The search the learner trains with does it the other way: the move head gives
priors, the value head judges positions, and the most-visited move is played.
On the champion connect4-L5-pol-00190 (no search 0.705; ladder of 168 games)
the loop's path gave 0.589 (recorded) / 0.670 (current accounting) at 200
positions per move, and the correct search gave 0.815 (swarm/agents/verdict/out).
No promotion used the faulty path (eval_budget_decides False, h2h_budget 0), so
no recorded promotion changes.

CHANGE: harness.budgeted_search.make_two_head_search builds the learner's own
kind of search (PolicyValueEvaluator, no exploration noise, select_by visits).
CycleLoopConfig.two_head_search=True makes the loop use it for the score with
thinking, the parallel ladder workers, and the thinking head-to-head (both
sides). Default False: the old path is unchanged, number for number.

PREDICTION, written before the measurement, on the champion
connect4-L5-pol-00190, standard 168-game ladder, 200 positions per move, one
thread on one core:
  (a) through the loop's own player-building function with two_head_search=True
      the score is within 0.005 of 0.8155 (the verdict's correct two-head
      search, 0.81548); it is expected to be identical, since it is the same
      search, so any larger gap means the fix is not the search it claims to be;
  (b) with two_head_search=False the score is 0.6696 within 0.005 (the old
      path, current accounting): the old numbers stay reproducible;
  (c) the gap between (a) and (b) is above 0.10.
Refuted if (a) misses its band; (b) failing means the default changed.
tests/test_two_head_search.py fails on the old path."""


def main() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    register_once(
        store,
        experiment_id=EXPERIMENT_ID,
        hypothesis=HYPOTHESIS,
        changes=("two_head_search setting (default off): the loop's score with thinking "
                 "and thinking head-to-head use the learner's own two-head search for "
                 "policy-value learners; no change when off"),
        conditions={
            "task_ref": task.ref,
            "benchmark_ref": task.benchmark.ref,
            "config": {"core": 3, "threads": 1, "budget": 200,
                       "policy": "connect4-L5-pol-00190"},
            "seed": 0,
        },
        prior_art=["exp-029-two-heads-extended", "exp-030-search-budget-on-champion"],
        input_policies=["connect4-L5-pol-00190"],
        tags=["loop-fix", "measurement"],
    )
    print(f"registered {EXPERIMENT_ID}")


if __name__ == "__main__":
    main()
