"""Size sweep for separate networks, seeds 100-109. Resumable: ms_sweep_sep.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms import *
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ms_sweep_sep.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
SIZES = [4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 56, 64, 72, 80, 96]
for nm in NAMES:
    for N in SIZES:
        key = f"{nm}|{N}"
        if key in res: continue
        runs = [alone(nm, N, s) for s in range(100, 110)]
        good = [r for r in runs if r["ok"]]
        res[key] = dict(ok=len(good), steps=[r["steps"] for r in runs], compute=[r["compute"] for r in runs], C=runs[0]["C"],
                        okl=[r["ok"] for r in runs])
        json.dump(res, open(OUT, "w"))
        med = float(np.median([r["compute"] for r in good])) if good else None
        print(key, "ok", len(good), "median steps(ok)", np.median([r["steps"] for r in good]) if good else None, "median compute(ok)", med, flush=True)
        if len(good) == 10 and N >= 12 and nm != "B1":
            pass
