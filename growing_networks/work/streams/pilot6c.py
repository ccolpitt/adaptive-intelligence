import numpy as np
from heldout import *
rows = [run_seed(s) for s in range(100, 108)]
rows = [r for r in rows if r]
print("n", len(rows), "H", [r["h"] for r in rows])
for k in rows[0]:
    if k in ("h",):
        continue
    if k == "baselines":
        print(k, {b: round(float(np.mean([r[k][b] for r in rows])), 2) for b in rows[0][k]})
    else:
        print(k, "test %.2f train %.2f" % (np.mean([r[k]["test"] for r in rows]), np.mean([r[k]["train"] for r in rows])))
