"""Control (not registered): b_overlap 4 with every separate network given the SAME full input layout as the shared network
(all 64 slot columns), sizes/step sizes re-tuned on seeds 100-103; shared side as cached for ur001. Seeds 200-209."""
from ur import *
fam, n = "b_overlap", 4
ts = family(fam, n); sh = jload(CACHE / f"sh_{fam}_{n}_easy_hard.json"); order = [r for r in jload(CACHE / f"ev_{fam}_{n}_easy_hard.json")["rows"]["200"]["sep"]["per"]]
rowsA = jload(CACHE / f"ev_{fam}_{n}_easy_hard.json")["rows"]
full = [dict(t, cols=torch.arange(64)) for t in ts]
cfg = {}
for t in full:
    best = None
    for N in [16, 24, 32, 48, 64]:
        for lr in LRS:
            rs = [alone(t, N, s, lr=lr, max_steps=2500) for s in TUNE_SEEDS]
            nok = sum(r["ok"] for r in rs); med = float(np.median([r["compute"] for r in rs]))
            if nok >= 3 and (best is None or med < best[2]): best = (N, lr, med)
    cfg[t["name"]] = best or (64, 0.03, None); print(t["name"], cfg[t["name"]], flush=True)
ratios = []; allok = 0
names = [p[0] for p in rowsA["200"]["sep"]["per"]]; byn = {t["name"]: t for t in full}
for s in range(200, 210):
    sep = [alone(byn[nm], cfg[nm][0], s, lr=cfg[nm][1]) for nm in names]
    c = sum(r["compute"] for r in sep); allok += all(r["ok"] for r in sep)
    ratios.append(rowsA[str(s)]["sh"]["compute"] / c)
print(f"RESULT b_overlap 4, separate networks given all 64 slot columns: ratio median {np.median(ratios):.2f} (range {min(ratios):.2f} to {max(ratios):.2f}), below 1 in {sum(r<1 for r in ratios)}/10, separate all right {allok}/10")
jsave(CACHE / "ur006_summary.json", dict(ratios=ratios, cfg=cfg))
