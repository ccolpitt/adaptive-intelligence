"""Driver: tune both sides on tuning seeds (100..103), evaluate on fresh seeds. Caches in JSON files next to this file."""
import json, time, sys, os
from ul import *
CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True)
TUNE_SEEDS = [100, 101, 102, 103]
SEP_N = [12, 16, 24, 32, 48, 64]; LRS = [0.03, 0.1]
SH_N = [16, 24, 32, 48, 64, 96, 128]


def jload(p, d=None): return json.load(open(p)) if os.path.exists(p) else (d if d is not None else {})
def jsave(p, o): json.dump(o, open(p, "w"))


def tune_sep(fam, t, need=3, cap=2500):
    f = CACHE / f"sep_{fam}.json"; c = jload(f)
    if t["name"] in c: return c[t["name"]]
    best = None; table = {}
    for N in SEP_N:
        for lr in LRS:
            rs = [alone(t, N, s, lr=lr, max_steps=cap) for s in TUNE_SEEDS]
            nok = sum(r["ok"] for r in rs); med = float(np.median([r["compute"] for r in rs])); table[f"{N}|{lr}"] = (nok, med)
            if nok >= need and (best is None or med < best[2]): best = (N, lr, med)
    c = jload(f); c[t["name"]] = dict(N=best[0], lr=best[1], med=best[2], table=table) if best else dict(N=64, lr=0.03, med=None, table=table)
    jsave(f, c); return c[t["name"]]


def sep_cfg(fam, tasks): return {t["name"]: (lambda r: (r["N"], r["lr"]))(tune_sep(fam, t)) for t in tasks}


def run_seq(tasks, N, lr, seed, **kw): return teach_sequence(tasks, N, seed, lr=lr, **kw)


def tune_shared(fam, n, tasks, tag, grid_N=None, need=3, **kw):
    f = CACHE / f"sh_{fam}_{n}_{tag}.json"; c = jload(f)
    if c: return c
    best = None; table = {}
    for N in (grid_N or SH_N):
        for lr in LRS:
            rs = [teach_sequence(tasks, N, s, lr=lr, **kw) for s in TUNE_SEEDS]
            nok = sum(r["all_ok"] for r in rs); med = float(np.median([r["compute"] for r in rs])); table[f"{N}|{lr}"] = (nok, med)
            print(f"   tune {fam} n={n} {tag} N={N} lr={lr}: ok {nok}/4 med {med:.2e}", flush=True)
            if nok >= need and (best is None or med < best[2]): best = (N, lr, med)
    c = dict(N=best[0], lr=best[1], med=best[2], table=table) if best else dict(N=max(grid_N or SH_N), lr=0.03, med=None, table=table)
    jsave(f, c); return c


def evaluate(fam, n, order_names, tag, seeds, tasks_by_name, cfg_sep, sh, **kw):
    """Returns per-seed rows: shared compute, separate compute, ratio, all right flags."""
    f = CACHE / f"ev_{fam}_{n}_{tag}.json"; c = jload(f)
    tasks = [tasks_by_name[nm] for nm in order_names]; rows = c.get("rows", {})
    for s in seeds:
        if str(s) in rows: continue
        sh_r = teach_sequence(tasks, sh["N"], s, lr=sh["lr"], **kw)
        sep = [alone(tasks_by_name[nm], cfg_sep[nm][0], s, lr=cfg_sep[nm][1]) for nm in order_names]
        rows[str(s)] = dict(sh=dict(compute=sh_r["compute"], ok=sh_r["all_ok"], stages=sh_r["stages"], N=sh_r["N"]),
                            sep=dict(compute=sum(r["compute"] for r in sep), ok=all(r["ok"] for r in sep),
                                     per=[(r["task"], r["compute"], r["ok"]) for r in sep]))
        jsave(f, dict(rows=rows))
    return rows


def summarize(rows):
    S = sorted(rows, key=int); sh = np.array([rows[s]["sh"]["compute"] for s in S]); sp = np.array([rows[s]["sep"]["compute"] for s in S])
    pr = sh / sp; return dict(n=len(S), ratio_paired_median=float(np.median(pr)), lo=float(pr.min()), hi=float(pr.max()),
        ratio_of_medians=float(np.median(sh) / np.median(sp)), below1=int((pr < 1).sum()),
        sh_ok=int(sum(rows[s]["sh"]["ok"] for s in S)), sep_ok=int(sum(rows[s]["sep"]["ok"] for s in S)),
        sh_med=float(np.median(sh)), sep_med=float(np.median(sp)))
