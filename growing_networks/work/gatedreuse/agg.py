"""agg.py TAG [seeds-filter]: per family and size, median ratio to S1 (and to fresh_w) and gates open per later task."""
import sys, glob, re
from gr import *
tag = sys.argv[1]
rows_all = []
for f in sorted(glob.glob(str(MYC / f"rows_{tag}_*.json")), key=lambda p: (re.match(r".*_(\w+?)_(\d+)\.json", p).group(1), int(re.match(r".*_(\w+?)_(\d+)\.json", p).group(2)))):
    m = re.match(rf"rows_{tag}_(\w+?)_(\d+)\.json", Path(f).name); fm, n = m.group(1), int(m.group(2)); R = jload(f)
    keys = [k for k in next(iter(R.values())) if k not in ("s1",)]
    for k in keys:
        S = [s for s in R if k in R[s]]
        r1 = np.array([R[s][k]["compute"] / R[s]["s1"]["compute"] for s in S])
        rf = np.array([R[s][k]["compute"] / R[s]["fresh_w"]["compute"] for s in S if "fresh_w" in R[s]])
        ok = sum(bool(R[s][k].get("all_ok", R[s][k].get("ok"))) for s in S)
        g = ""
        if "stages" in R[S[0]][k] and "open_h" in R[S[0]][k]["stages"][-1]:
            oh = np.median([np.mean([x["open_h"] for x in R[s][k]["stages"][1:]] or [0]) for s in S]); oa = np.median([np.mean([x["open_a"] for x in R[s][k]["stages"][1:]] or [0]) for s in S])
            av = np.median([np.mean([x["avail_h"] + x["avail_a"] for x in R[s][k]["stages"][1:]] or [0]) for s in S])
            g = f"open/task hidden {oh:.1f} answer {oa:.1f} of {av:.0f}"
        print(f"{fm:7s}{n:3d} {k:10s} seeds {len(S):2d} ratio_s1 {np.median(r1):6.2f} ({r1.min():.2f}-{r1.max():.2f})  vs fresh_w {np.median(rf) if len(rf) else float('nan'):5.2f}  right {ok}/{len(S)}  {g}")
