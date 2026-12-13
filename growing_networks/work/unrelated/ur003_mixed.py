"""ur003: mixed curriculum. Skills taught in turn (R,L,B,R,L,B,R,L) vs grouped (R,R,R,L,L,L,B,B). Per-stage cost / cost of the same task alone."""
import sys, time
from ur import *
seeds = list(range(200, 210))
res = {}
for fam, tag in [("d_mixed", "mixed"), ("d_grouped", "grouped")]:
    ts = family(fam, 8); byname = {t["name"]: t for t in ts}
    cfg = sep_cfg(fam, ts); order = [t["name"] for t in ts]
    t0 = time.time(); sh = tune_shared(fam, 8, ts, tag, grid_N=[32, 48, 64, 96, 128]); print(fam, "shared", sh["N"], sh["lr"], f"{time.time()-t0:.0f}s", flush=True)
    rows = evaluate(fam, 8, order, tag, seeds, byname, cfg, sh)
    sm = summarize(rows); print("RESULT", fam, tag, {k: round(v, 3) for k, v in sm.items()}, flush=True)
    per = {}
    for s in seeds:
        r = rows[str(s)]; alone_c = {nm: c for nm, c, _ in r["sep"]["per"]}
        per[s] = [(st["task"], st["compute"] / alone_c[st["task"]], st["steps"], st["ok"]) for st in r["sh"]["stages"]]
    res[tag] = dict(summary=sm, order=order, per=per)
jsave(CACHE / "ur003_summary.json", res)
skill = lambda nm: nm[0]
for tag in res:
    print("\n", tag, "median stage ratio (stage cost / same task alone) by position")
    order = res[tag]["order"]; M = np.array([[x[1] for x in res[tag]["per"][s]] for s in seeds if len(res[tag]["per"][s]) == 8])
    print(" n complete seeds", len(M))
    for i, nm in enumerate(order): print(f"  pos {i+1} {nm}: median {np.median(M[:, i]):.2f}  ({M[:,i].min():.2f}-{M[:,i].max():.2f})")
