"""Size sweep for the shared sequence B1..B4, seeds 100-109. Resumable: ms_sweep_shared.json."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms import *
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ms_sweep_shared.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
SIZES = [int(a) for a in sys.argv[1:]] or [24, 32, 40, 48, 64, 96, 128]
for N in SIZES:
    key = str(N)
    if key in res: continue
    runs = [teach_sequence(NAMES, N, s) for s in range(100, 110)]
    res[key] = dict(ok=[r["all_ok"] for r in runs], compute=[r["compute"] for r in runs], steps=[r["steps"] for r in runs],
                    stage_steps=[[st["steps"] for st in r["stages"]] for r in runs], C=runs[0]["C"])
    json.dump(res, open(OUT, "w"))
    good = [r for r in runs if r["all_ok"]]
    print(key, "all right", len(good), "median compute(ok)", np.median([r["compute"] for r in good]) if good else None,
          "median steps(ok)", np.median([r["steps"] for r in good]) if good else None, flush=True)
