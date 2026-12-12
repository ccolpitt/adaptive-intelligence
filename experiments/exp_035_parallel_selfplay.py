"""exp-035: play self-play games three at a time in processes (selfplay_workers=3).

The baseline is exp-034's `main` arm (same seed 301, same recipe, same exact
speed settings). The one change: self-play games are played in groups of three,
each group with the same weights, so a game can be played with weights up to two
games (eight training steps) out of date. Training still runs in game order.

    register:  python experiments/exp_035_parallel_selfplay.py register
    run:       python experiments/exp_035_parallel_selfplay.py run --root DIR
"""
from _common import DECISION_CRITERIA, Store, register_once

from harness.tasks.connect4_ladder import Connect4LadderTask

EXPERIMENT_ID = "exp-035-parallel-selfplay"

HYPOTHESIS = f"""\
CONTEXT: exp-031 measured that playing three self-play games at a time cuts the
seconds per game from 3.4 to 1.4 on this machine (2.4 times), and that the
games look the same as one-at-a-time games on 60 games (length, first-player
wins, move distribution). It did not measure whether LEARNING per game is
harmed by the games using weights up to two games old. The baseline is the
`main` arm of exp-034-c4-from-nothing-main: same seed 301, same recipe.

HYPOTHESIS: playing self-play games three at a time gives the same learning per
game as one at a time (the staleness is at most 8 training steps out of
thousands), and therefore reaches any given score in less than half the hours.

PREDICTION: over the cycles both arms have finished (compare at equal numbers
of games), the mean difference in the single-look ladder score (par minus main)
is within 0.09 of zero (one seed per arm, 168 games per score, so this is all
the test can see) AND par's seconds per cycle are at most 0.5 of main's.
Refuted if par is lower than main by more than 0.09 averaged over its last five
cycles, or its cycle time is above 0.7 of main's. A smaller gap is inconclusive.
Both arms share three real cores with each other (logical 0,1,2 versus 8,9,10),
so seconds are measured under that shared load, for both.

{DECISION_CRITERIA}"""


def register() -> None:
    store = Store("store")
    task = Connect4LadderTask()
    register_once(
        store, experiment_id=EXPERIMENT_ID, hypothesis=HYPOTHESIS,
        changes="selfplay_workers 0 -> 3; everything else equal to exp-034 main arm",
        conditions={"task_ref": task.ref, "benchmark_ref": task.benchmark.ref,
                    "config": {"games_per_cycle": 200, "selfplay_workers": 3,
                               "baseline": "exp-034-c4-from-nothing-main main arm",
                               "renderer": "connect4_v2", "self_play_only": True},
                    "seed": 301},
        prior_art=["exp-031-faster-loop", "exp-034-c4-from-nothing-main"],
        tags=["lineage-5", "swarm-c4-zero", "parallel-selfplay"])


def run(root, cycles: int) -> None:
    import exp_034_c4_zero as base
    base.EXPERIMENT_ID = EXPERIMENT_ID
    base.HYPOTHESIS = HYPOTHESIS
    base.run("par", root, cycles, False)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("register")
    r = sub.add_parser("run")
    r.add_argument("--root", type=Path, required=True)
    r.add_argument("--cycles", type=int, default=300)
    a = ap.parse_args()
    register() if a.cmd == "register" else run(a.root, a.cycles)
