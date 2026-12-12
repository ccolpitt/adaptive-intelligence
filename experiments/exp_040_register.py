"""Registers exp-040 (policy-gradient methods at equal core-hours) and exp-041 (shaping)
and exp-042 (head start). Run once per id from the worktree root; re-running confirms."""
import sys
from _common import Store, register_once
from harness.tasks.connect4_ladder import Connect4LadderTask

H040 = """\
CONTEXT: The score of record is the move head alone, no search, on the 14 standard
openings of the solver ladder (168 games, version 1 = standard part of version 2). The
search-trained two-head recipe (exp-028) from nothing reached 0.348/0.402/0.384 (seeds
101-103, 18 cycles of 200 games, about 4.5 core-hours each; swarm/agents/openings control
arm), and about 0.13 / 0.17 / 0.33 at the first 1 / 2 / 4 core-hours of its curve.
The earlier value-learning lines (DQN family) topped out at 0.113.

HYPOTHESIS: PPO self-play against a pool of its own past versions (no search, the same
network body, reward +1/0/-1 at the end only) plays about 100 times more games per core-hour
than the search recipe, so at equal core-hours it scores higher early, but it levels off
below the search recipe. A2C (same code, one gradient step per batch, no clipping) is
cheaper per step and less stable, so it scores below PPO.

PREDICTION, written before the runs: 2 seeds per method (seeds 1, 2), score of record
(standard 14 openings, no search) at 1, 2 and 4 core-hours of training CPU time:
(a) PPO mean >= 0.20 at 1 core-hour and >= 0.25 at 2 core-hours, i.e. at least +0.05 over the
search recipe's 0.13 and 0.17 at the same hours; (b) PPO at 4 core-hours is below the search
recipe's ~0.33 (it levels off; the gap is negative); (c) A2C mean is at least 0.03 below PPO
at 2 core-hours. Each part is judged separately. Seed spread of one 168-game reading is about
0.06, so with 2 seeds a difference under about 0.05 is not distinguishable and is reported as
'no clear difference'. Second reading (not part of the prediction): fresh-openings score
(version 2 headline) and the take-win / block-forced-loss rates on random-play positions."""

H041 = """\
CONTEXT: exp-040 gives the best policy-gradient setup. Earlier shaping (exp-007, exp-011 to
exp-015) helped only from a cold start. HYPOTHESIS: one small shaping reward added to the best
policy-gradient setup, one at a time, changes the score of record at 1 core-hour. Arms: step
(-0.01 per own move, encourages finishing) and threat (+0.05 when a move makes a new three in
a row with the fourth cell empty). PREDICTION: neither arm improves the standard score at 1
core-hour by 0.05 or more over the unshaped arm (2 seeds each); 'threat' is the more likely to
lift the take-win rate. Differences below 0.05 are reported as no clear difference."""

H042 = """\
CONTEXT: The search recipe from nothing needs about 4 core-hours for 0.33-0.40 on the score of
record. HYPOTHESIS: starting that recipe from the best cheap policy-gradient policy (weights
copied, fresh optimizer and empty buffer) reaches a given score in fewer core-hours than from
nothing. PREDICTION: starting from policy-gradient weights, the search recipe's first cycles
score above the from-nothing control's same cycles (cycle 3 mean >= control's 0.12 + 0.05),
unless the cold-restart collapse seen in exp-029 (0.23 lost) happens, which would refute."""

CFG = {"methods": ["ppo", "a2c"], "seeds": [1, 2], "marks_core_hours": [0.25, 0.5, 1, 2, 3, 4],
       "games_per_iteration": {"ppo": 64, "a2c": 32}, "reward": "terminal +1/0/-1",
       "opponents": "50% current self (both seats learned), 50% pool of past selves (3 per iteration)"}

def main():
    store = Store("store")
    task = Connect4LadderTask()
    store.tasks.register(task.definition())
    for eid, hyp, changes, cfg, tags in [
        ("exp-040-policy-gradient-methods", H040, "new learner family: PPO/A2C self-play, no search", CFG, ["methods"]),
        ("exp-041-pg-shaping", H041, "shaping reward arms on the best PG setup", {"arms": ["none", "step", "threat"]}, ["shaping"]),
        ("exp-042-head-start", H042, "search recipe started from PG weights", {"start": "best PG milestone"}, ["head-start"])]:
        prior = ["exp-029-two-heads-extended"] + (["exp-040-policy-gradient-methods"] if eid != "exp-040-policy-gradient-methods" else [])
        register_once(store, experiment_id=eid, hypothesis=hyp, changes=changes,
                      conditions={"task_ref": task.ref, "benchmark_ref": "connect4-benchmark@v2 (standard part = v1)",
                                  "config": cfg, "seed": 1},
                      prior_art=prior, input_policies=[], tags=["swarm-c4-methods"] + tags)
        print("registered", eid)

main()
