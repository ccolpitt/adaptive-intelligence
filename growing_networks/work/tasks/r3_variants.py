"""Variants of the climb up to the rung 'less' (the rung where an unprotected network stops).
plain      nothing frozen; go back to a rung only when it slips; may grow while restoring
plain_nogrow  same, but no node is added while an older rung is being restored
plain_slow same as plain with step size 0.003 instead of 0.01 for the small rungs
freeze     everything earlier frozen, new rung reads it
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r3_climb import climb  # noqa: E402

CAP = {"copy": 6000, "not": 6000, "and": 6000, "or": 6000, "same": 6000, "different": 6000, "expr3": 6000,
       "equal": 6000, "less": 6000}
VARIANTS = {
    "plain": dict(mode="plain"),
    "plain_nogrow": dict(mode="plain", restore_grow=False),
    "plain_slow": dict(mode="plain", rate=0.003),
    "freeze": dict(mode="freeze"),
}
RUNGS_TO_LESS = list(CAP)


def run(variant, rep, seed):
    net, rows = climb(rep, seed, rungs=RUNGS_TO_LESS, max_steps=CAP, **VARIANTS[variant])
    last = rows[-1]
    first_fail = next((r["rung"] for r in rows if not (r["mastered"] and r["all_kept"])), None)
    k = 0
    for r in rows:
        if r["mastered"] and r["all_kept"]:
            k += 1
        else:
            break
    return dict(rungs_kept=k, first_fail=first_fail, hidden=last["hidden"], conn=last["conn"],
                work=sum(r["work"] for r in rows), kept_less=float(last["kept"]["less"]), kept_equal=float(last["kept"]["equal"]))


if __name__ == "__main__":
    import time
    for v in VARIANTS:
        for seed in (100, 101):
            t = time.time()
            print(v, seed, run(v, "onehot", seed), round(time.time() - t), flush=True)
