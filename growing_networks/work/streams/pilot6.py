import numpy as np
from heldout import *
a, b, y = questions("add", NMAX)
for h in (2, 4, 12):
    out = {}
    for seed in range(100, 108):
        tr, te = split(seed)
        bl = baselines(a, b, y, tr, te)
        for arm in ("onehot", "emb", "numbers", "sym_after_num", "sym_after_shuffled"):
            r = run_arm(arm, seed, h, tr, te)
            out.setdefault(arm, []).append((r["test"], r["train"], r["steps"] is not None))
        out.setdefault("common", []).append((bl["common"], 0, 0)); out.setdefault("nearest", []).append((bl["nearest"], 0, 0))
        out.setdefault("swapped", []).append((bl["swapped_else_nearest"], 0, 0))
    print("H", h, {k: round(float(np.mean([x[0] for x in v])), 2) for k, v in out.items()}, "mastered", {k: sum(x[2] for x in v) for k, v in out.items() if k not in ("common", "nearest", "swapped")}, flush=True)
