"""One command, about 4 minutes, that would show the main finding wrong (20261216).
Claim tested: Levenberg-Marquardt with a squared hinge loss learns the 30 tasks with far fewer showings of each question
than the bank's Adam learner. Uses other random starts (default 12090-12092), writes to a temporary file, prints the
medians per group and deletes the file.
  OMP_NUM_THREADS=1 taskset -c 0 .venv/bin/python growing_networks/work/exposures/check_other_seeds.py [seed seed ...]
"""
import sys, os, statistics, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.dont_write_bytecode = True
import ex03_combined as ex, agg02, tasks30
tmp = HERE / "results" / "tmp_check_other_seeds.jsonl"
ex.OUT = tmp
seeds = [int(s) for s in sys.argv[1:]] or [12090, 12091, 12092]
try:
    ex.run_all(["control", "lm_hinge"], seeds, tasks30.ALL)
    S = agg02.table(agg02.load(tmp), "showings")
    for a in ("control", "lm_hinge"):
        print(a, {g: statistics.median([S[(a, t)]["median"] for t in tasks30.ALL if tasks30.GROUP[t] == g]) for g in ("easy", "middle", "hard")},
              "tasks learned on >=2 of %d starts:" % len(seeds), sum(S[(a, t)]["learned"] >= 2 for t in tasks30.ALL))
finally:
    if tmp.exists():
        tmp.unlink()
