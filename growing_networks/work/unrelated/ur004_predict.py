"""ur004: can a cheap measure before teaching task B predict the stage cost? probe = loss on B after 20 steps on B alone,
on the network so far versus a fresh network of the same size."""
import sys, time
from ur import *
seeds = list(range(300, 310))
CASES = [("a_brackets", 4, "easy_hard"), ("c_ops", 4, "easy_hard"), ("c_ops", 8, "easy_hard"), ("b_overlap", 4, "easy_hard"), ("e_same_pair", 4, "easy_hard"), ("e_same_pair", 8, "easy_hard"), ("d_mixed", 8, "mixed")]
pts = []
for fam, n, tag in CASES:
    ts = family(fam, n); byname = {t["name"]: t for t in ts}; cfg = sep_cfg(fam, ts)
    sh = jload(CACHE / f"sh_{fam}_{n}_{tag}.json")
    if not sh: print("no shared tuning for", fam, n, tag); continue
    natural = [t["name"] for t in ts]
    order = natural if (fam.startswith("a_") or fam == "d_mixed") else sorted(natural, key=lambda k: tune_sep(fam, byname[k])["med"] or 1e18)
    tasks = [byname[k] for k in order]
    for s in seeds:
        r = teach_sequence(tasks, sh["N"], s, lr=sh["lr"], probe=20)
        al = {t["name"]: alone(t, cfg[t["name"]][0], s, lr=cfg[t["name"]][1]) for t in tasks}
        for i, st in enumerate(r["stages"]):
            if i == 0: continue
            pts.append(dict(fam=fam, n=n, seed=s, pos=i, task=st["task"], ratio=st["compute"] / al[st["task"]]["compute"], ok=st["ok"],
                            p20=st["loss_shared"] / st["loss_fresh"], p0=st["loss0"] / st["loss0_fresh"], d20=st["loss_fresh"] - st["loss_shared"],
                            a20=st["acc_loss_shared"] if "acc_loss_shared" in st else st.get("acc_loss_shared", 0)))
    print("done", fam, flush=True); jsave(CACHE / "ur004_points.json", pts)
def rank(v):
    o = np.argsort(np.argsort(v, kind='stable'), kind='stable').astype(float)
    for u in set(v):
        m = [i for i, x in enumerate(v) if x == u]
        if len(m) > 1: o[m] = np.mean(o[m])
    return o
def sp(a, b):
    return float(np.corrcoef(rank(list(a)), rank(list(b)))[0, 1])
y = [p["ratio"] for p in pts]
print("pooled points", len(pts))
for nm in ["p20", "p0", "d20"]:
    print(f"pooled spearman {nm} vs stage ratio: {sp([p[nm] for p in pts], y):.2f}")
out = {}
within = []
for fam, nn, _t in CASES:
    q = [p for p in pts if p["fam"] == fam and p["n"] == nn]
    if len(q) > 5: within.append(sp([p['p20'] for p in q],[p['ratio'] for p in q])); print(f"{fam}: n={len(q)} spearman p20 {sp([p['p20'] for p in q],[p['ratio'] for p in q]):.2f}; median p20 {np.median([p['p20'] for p in q]):.2f}; median ratio {np.median([p['ratio'] for p in q]):.2f}")
# decision rule: share if p20 < thr. Report how often the rule picks the cheaper of {share, start afresh}: share cheaper when ratio < 1
for thr in [0.3, 0.5, 0.7, 0.9]:
    pick = [p["p20"] < thr for p in pts]; good = [(pk and p["ratio"] < 1) or ((not pk) and p["ratio"] >= 1) for pk, p in zip(pick, pts)]
    print(f"rule: share if p20<{thr}: correct decisions {np.mean(good):.2f}; share chosen {np.mean(pick):.2f}; actually cheaper to share {np.mean([p['ratio']<1 for p in pts]):.2f}")

print("within-family spearman p20 (list):", [round(w, 2) for w in within], "median", float(np.median(within)))
jsave(CACHE / "ur004_within.json", within)
