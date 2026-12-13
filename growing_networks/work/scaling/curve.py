"""Cost of adding task number k (stage k of the 16-task run) beside the separate cost of the same task, medians over seeds 640-649."""
import json, numpy as np, bill1
bill1.SEEDS[:] = [640, 650]
c = json.load(open(bill1.R.parent / "sepcache.json"))
lines = ["stage | task | separate cost of the task | baseline stage cost | baseline / separate | best-recipe stage cost | best / separate | best-recipe steps | baseline steps"]
base = bill1.rows(16, "base"); best = bill1.rows(16, "h_pool256_k4_q25"); seeds = [r["seed"] for r in best]
bm = {r["seed"]: r for r in base}
names = [s["task"] for s in best[0]["stages"]]
for k in range(16):
    sep = np.array([c[f"c_ops|16|{s}"]["per"][k] for s in seeds]); b = np.array([bm[s]["stages"][k]["compute"] for s in seeds]); h = np.array([r["stages"][k]["compute"] for r in best])
    lines.append(f"{k+1} | {names[k]} | {np.median(sep):.2e} | {np.median(b):.2e} | {np.median(b/sep):.1f} | {np.median(h):.2e} | {np.median(h/sep):.1f} | {np.median([r['stages'][k]['steps'] for r in best]):.0f} | {np.median([bm[s]['stages'][k]['steps'] for s in seeds]):.0f}")
# cumulative ratio after k tasks
cum = []
for k in (4, 8, 12, 16):
    sepk = np.array([sum(c[f"c_ops|16|{s}"]["per"][:k]) for s in seeds]); hk = np.array([sum(x["compute"] for x in r["stages"][:k]) for r in best]); bk = np.array([sum(x["compute"] for x in bm[s]["stages"][:k]) for s in seeds])
    cum.append(f"after {k} tasks of the 16-task run: best {np.median(hk/sepk):.1f}x separate, baseline {np.median(bk/sepk):.1f}x separate")
open(bill1.R.parent / "curve.md", "w").write("\n".join(lines + [""] + cum) + "\n"); print("\n".join(lines + [""] + cum))
