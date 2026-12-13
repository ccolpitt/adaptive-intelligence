"""run_fam.py FAM N [seeds-set] : tune shared size/lr on tuning seeds, evaluate on fresh seeds in easy-to-hard order (and reversed at n<=4)."""
import sys, time
from ur import *
fam, n = sys.argv[1], int(sys.argv[2]); seeds = list(range(200, 210))
ts = family(fam, n); byname = {t["name"]: t for t in ts}; cfg = sep_cfg(fam, ts)
med = {}
for t in ts: med[t["name"]] = tune_sep(fam, t)["med"] or 1e18
natural = [t["name"] for t in ts]
easy = natural if fam.startswith("a_") else sorted(natural, key=lambda k: med[k])
orders = {"easy_hard": easy}
if n <= 4 or fam == "c_ops": orders["reversed"] = easy[::-1]
grid = SH_N if n <= 4 else [32, 48, 64, 96, 128, 192]
out = {}
for tag, order in orders.items():
    tasks = [byname[k] for k in order]
    t0 = time.time(); sh = tune_shared(fam, n, tasks, tag, grid_N=grid)
    print(f"{fam} n={n} {tag}: shared size {sh['N']} lr {sh['lr']} (tuned {time.time()-t0:.0f}s) order {order}", flush=True)
    rows = evaluate(fam, n, order, tag, seeds, byname, cfg, sh)
    sm = summarize(rows); out[tag] = sm
    print(f"RESULT {fam} n={n} {tag}: ratio median {sm['ratio_paired_median']:.2f} (range {sm['lo']:.2f}-{sm['hi']:.2f}), below 1 in {sm['below1']}/10, shared all-right {sm['sh_ok']}/10, separate all-right {sm['sep_ok']}/10, shared {sm['sh_med']:.2e} sep {sm['sep_med']:.2e}", flush=True)
jsave(CACHE / f"summary_{fam}_{n}.json", out)
