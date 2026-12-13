"""Invariant check: champion alone, and champion behind a perfect reader, on the standard yardstick."""
import time
from perception.core import *  # noqa
from harness.tasks.connect4_ladder import SolverLadderBenchmark

champ = load_champion()
q = champion_q(champ)
bench = SolverLadderBenchmark()
t = time.time()
r = bench.score(q)
print("champion alone", round(r.score, 4), r.detail["per_rung"], f"{time.time()-t:.0f}s", flush=True)


def perfect(obs):
    # draw, then read with a perfect reader = the symbols themselves
    return q(labels_to_obs(obs_to_labels(obs)))


r = bench.score(perfect)
print("champion behind perfect reader", round(r.score, 4))
