"""rep.py ARMS... : table of arms at 4, 8, 16 tasks on the seeds in the files; `rep.py --json EXPID arm1 arm2..` writes results."""
import sys, json, numpy as np
import bill1
from bill1 import terms, rows



def table(arms, ns=(4, 8, 16), fam="c_ops", tag=""):
    print("arm | n | ratio to separate | total vs base | new | lessons | tests | extra | slips | steps | all right")
    for n in ns:
        b = np.median(terms(n, "base", fam=fam)["total"]) if False else None
        base = {r["seed"]: r["compute"] for r in rows(n, "base", fam=fam)}
        for a in arms:
            try: rs = rows(n, a, fam=fam, tag=tag)
            except FileNotFoundError: continue
            t = terms(n, a, fam=fam, tag=tag); m = lambda k: float(np.median(t[k]))
            rel = [r["compute"] / base[r["seed"]] for r in rs if r["seed"] in base]
            print(f"{a} | {n} | {m('ratio'):.1f} | {np.median(rel) if rel else float('nan'):.2f} | {m('new'):.2e} | {m('lessons'):.2e} | {m('tests'):.2e} | {m('extra'):.1e} | {m('slips'):.0f} | {m('steps'):.0f} | {sum(t['ok'])}/{len(t['ok'])}")


if __name__ == "__main__":
    table(sys.argv[1:])
