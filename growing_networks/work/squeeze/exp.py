"""Registered experiments of agent `squeeze`, round eight. Usage:
  taskset -c 3 .venv/bin/python growing_networks/work/squeeze/exp.py sq001 [--dry] [--seeds 8300 8301 ...] [--tag NAME]
A normal run registers the experiment (once), runs it, writes growing_networks/work/squeeze/results/<id>_results.json (resumable) and reports.
--dry never registers or reports and writes results/dry_<id>_<tag>.json instead, so registered result files are never overwritten."""
import sys, json, argparse, os, time
import numpy as np
from sq import *

ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, ROOT)
from swarm import protocol

RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
SEEDS = list(range(8200, 8210))
LARGE = {"sumdiff": 20, "compare": 20, "calc": 16, "pointer": 16}
SMALL = {"sumdiff": 6, "compare": 2, "calc": 4, "pointer": 4}
CAP = {"sumdiff": 8000, "compare": 3000, "calc": 4000, "pointer": 4000}


# ------------------------------------------------------------------------------------------ cells
def cells_sq001():
    out = []
    sizes = {"sumdiff": [3, 4, 6, 8, 12, 20, 40], "compare": [1, 2, 4, 8, 20, 40], "calc": [3, 4, 6, 8, 16, 32], "pointer": [4, 6, 8, 16, 32]}
    for task, ss in sizes.items():
        for h in ss:
            for m in ("plain", "wd"):
                out.append(dict(task=task, kind="add", h=h, method=m))
    return out


def cells_sq002():
    out = []
    for task in LARGE:
        L = LARGE[task]
        out += [dict(task=task, kind="add", h=L, method="plain", arm="plain_L"),
                dict(task=task, kind="add", h=L, method="wd", wd=0.1, arm="wd_L"),
                dict(task=task, kind="add", h=L, method="act", act=0.03, arm="act_L"),
                dict(task=task, kind="add", h=L, method="prune", arm="prune_L"),
                dict(task=task, kind="add", h=1, method="grow", arm="grow"),
                dict(task=task, kind="add", h=SMALL[task], method="wd", wd=0.01, arm="small_wd")]
    return out


def cells_sq003():
    out = []
    for task in ("calc", "pointer"):
        for h in (2, 3, 4, 8, 16):
            for m in ("plain", "wd"):
                out.append(dict(task=task, kind="prod", h=h, method=m))
    for h in (2, 3, 4, 6):
        for m in ("plain", "wd"):
            out.append(dict(task="pointer", kind="softmax", h=h, method=m))
    # squeezing the group and the product neurons by growing from nothing and by pruning
    out.append(dict(task="calc", kind="add", h=4, method="plain")); out.append(dict(task="pointer", kind="add", h=4, method="plain"))
    for task, kind in (("calc", "prod"), ("pointer", "prod"), ("pointer", "softmax")):
        out.append(dict(task=task, kind=kind, h=1, method="grow"))
    for task in ("calc", "pointer"):
        out.append(dict(task=task, kind="prod", h=16, method="prune"))
    return out


def cells_sq004():
    return [dict(task="sumdiff", kind="add", h=h, method="long", wd=wd, arm=f"h{h}_wd{wd}") for h, wd in ((8, 0.1), (20, 0.01), (20, 0.1), (20, 0.3))]


def cells_sq005():
    out = []
    small = {"sumdiff": ("wd", 6), "compare": ("plain", 2), "calc": ("plain", 4), "pointer": ("plain", 4)}
    large = {"sumdiff": ("wd", 20), "compare": ("plain", 40), "calc": ("plain", 32), "pointer": ("plain", 32)}
    for task in LARGE:
        out.append(dict(task=task, kind="add", h=small[task][1], method=small[task][0], arm="small"))
        out.append(dict(task=task, kind="add", h=large[task][1], method=large[task][0], arm="large"))
        out.append(dict(task=task, kind="add", h=LARGE[task], method="plain", arm="plain_L"))
        out.append(dict(task=task, kind="add", h=LARGE[task], method="prune", arm="prune_L"))
    out.append(dict(task="pointer", kind="softmax", h=2, method="plain", arm="softmax_h2"))
    out.append(dict(task="pointer", kind="softmax", h=2, method="wd", arm="softmax_h2_wd"))
    return out


def cells_sq006():
    out = []
    for task in LARGE:
        out += [dict(task=task, kind="add", h=1, method="grow", arm="grow"),
                dict(task=task, kind="add", h=1, method="grow", wd=0.01, arm="grow_wd"),
                dict(task=task, kind="add", h=1, method="growprune", wd=0.01, arm="grow_wd_prune"),
                dict(task=task, kind="add", h=LARGE[task], method="plain", arm="plain_L")]
    return out


def cells_sq007():
    return [dict(task="sumdiff", kind="add", h=20, method="long", wd=wd, arm=f"h20_wd{wd}") for wd in (0.01, 0.03)]


def cells_sq008():
    out = []
    for wd in (0.0, 0.003, 0.01, 0.03, 0.1):
        out.append(dict(task="sumdiff", kind="add", h=1, method="grow", wd=wd, arm=f"grow_wd{wd}"))
    out.append(dict(task="sumdiff", kind="add", h=1, method="grow", wd=0.01, window=500, arm="grow_wd0.01_patient"))
    out.append(dict(task="sumdiff", kind="add", h=1, method="growprune", wd=0.01, arm="grow_wd0.01_prune"))
    out.append(dict(task="sumdiff", kind="add", h=20, method="plain", arm="plain_L"))
    for task in ("compare", "calc"):
        out.append(dict(task=task, kind="add", h=1, method="grow", wd=0.01, arm="grow_wd0.01"))
        out.append(dict(task=task, kind="add", h=LARGE[task], method="plain", arm="plain_L"))
    return out


def cells_sq009():
    return [dict(task="sumdiff", kind="add", h=1, method="grow", wd=0.01, window=w, cap=24000, arm=f"grow_w{w}") for w in (100, 200, 500, 1000, 2000)]


EXPS = {"sq009": cells_sq009, "sq008": cells_sq008, "sq006": cells_sq006, "sq007": cells_sq007, "sq005": cells_sq005, "sq001": cells_sq001, "sq002": cells_sq002, "sq003": cells_sq003, "sq004": cells_sq004}
AFTER = [0, 1000, 3000, 10000]
AFTER7 = [0, 3000, 10000, 40000]


exp_name = [""]


def arm_of(c):
    return c.get("arm") or f"{c['kind']}_{c['method']}_h{c['h']}"


def run_cell(c, seed):
    t = make_task(c["task"], seed); cap = CAP[c["task"]]
    m = c["method"]
    if m in ("plain", "wd", "act"):
        net, r = run_plain(t, c["h"], c["kind"], seed, wd=c.get("wd", 0.01 if m == "wd" else 0.0), act=c.get("act", 0.0), cap=cap)
    elif m == "prune":
        net, r = run_prune(t, c["h"], c["kind"], seed, cap=cap)
    elif m == "grow":
        net, r = run_grow(t, c["kind"], seed, wd=c.get("wd", 0.0), window=c.get("window", 200), cap=c.get("cap", 8000 if c["task"] == "sumdiff" else 4000), maxh=40 if c["kind"] != "softmax" else 8)
    elif m == "growprune":
        net, r = run_grow(t, c["kind"], seed, wd=c.get("wd", 0.0), cap=8000 if c["task"] == "sumdiff" else 4000, maxh=40)
        if r["fit"]:
            r0 = dict(r); prune_net(net, t); r = result(net, t, r0["steps"], dict(before_work=r0["work"], before_held=r0["held"], total_steps=r0["total_steps"]))
    elif m == "long":
        net = build(t, c["h"], c["kind"], seed)
        s, _, rec = train(net, t, 20000 if exp_name[0] != "sq007" else 60000, wd=c["wd"], after=AFTER if exp_name[0] != "sq007" else AFTER7)
        r = result(net, t, s, dict(rec={str(k): v[0] for k, v in rec.items()}, q=len(t.tr)))
        r["recheck"] = None
    r["baselines"] = t.baselines
    return r


def run(exp, seeds, outfile):
    res = json.load(open(outfile)) if os.path.exists(outfile) else {}
    t00 = time.time()
    for c in EXPS[exp]():
        key = c["task"] + "|" + arm_of(c)
        for seed in seeds:
            k2 = f"{key}|{seed}"
            if k2 in res: continue
            res[k2] = dict(cell=c, **run_cell(c, seed))
        json.dump(res, open(outfile, "w"))
        rs = [res[f"{key}|{s}"] for s in seeds]
        print(f"{key}: fit {sum(r['fit'] for r in rs)}/{len(rs)} held(fit) {mean([r['held'] for r in rs if r['fit']])} work {median([r['work'] for r in rs if r['fit']])} [{time.time()-t00:.0f}s]", flush=True)
    return res


def results_arms(exp, res, seeds):
    arms = {}
    for k, r in res.items():
        task, arm, seed = k.split("|")
        if int(seed) not in seeds: continue
        a = arms.setdefault(arm, {})
        a.setdefault(f"fit:{task}", []).append(r["fit"])
        a.setdefault(f"heldfit:{task}", []).append(r["held"] if r["fit"] else -1.0)
        a.setdefault(f"work:{task}", []).append(r["work"] if r["fit"] else None)
        a.setdefault(f"stored:{task}", []).append(r["stored"] if r["fit"] else None)
        if exp in ("sq004", "sq007"):
            for kk in (AFTER if exp == "sq004" else AFTER7):
                a.setdefault(f"held{kk}:{task}", []).append(r["rec"].get(str(kk)) if r["fit"] else None)
            g = (r["rec"].get("10000") - r["rec"].get("0")) if r["fit"] and "10000" in r["rec"] else 0.0
            a.setdefault(f"gain10000:{task}", []).append(g)
            g4 = (r["rec"].get("40000") - r["rec"].get("0")) if r["fit"] and "40000" in r["rec"] else 0.0
            a.setdefault(f"gain40000:{task}", []).append(g4)
            a.setdefault(f"steps:{task}", []).append(r["steps"])
    for task in LARGE:
        bl = [res[k]["baselines"] for k in res if k.startswith(task + "|") and int(k.split("|")[2]) in seeds]
        if bl and exp not in ("sq004", "sq007"):
            for b in bl[0]:
                vals = []
                for s in seeds:
                    ks = [k for k in res if k.startswith(task + "|") and k.endswith(f"|{s}")]
                    vals.append(res[ks[0]]["baselines"][b])
                arms.setdefault("base_" + b, {})[f"heldfit:{task}"] = vals
    return {"arms": arms}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("exp"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--tag", default="x")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    if a.seeds is None: a.seeds = list(range(8300, 8310)) if a.exp in ("sq005", "sq008", "sq009") else list(range(8200, 8208)) if a.exp == "sq007" else SEEDS
    import registry
    if not a.dry:
        registry.register(a.exp)
        outfile = os.path.join(RES, f"{a.exp}_results.json")
    else:
        outfile = os.path.join(RES, f"dry_{a.exp}_{a.tag}.json")
    exp_name[0] = a.exp
    res = run(a.exp, a.seeds, outfile)
    arms = results_arms(a.exp, res, a.seeds)
    if not a.dry:
        e = protocol.report(registry.ID[a.exp], arms, notes=registry.NOTES[a.exp], agent="squeeze")
        print(e["verdict"]); print(json.dumps(e["judge"], indent=0)[:3000])
    else:
        print(json.dumps({k: {m: v for m, v in d.items() if m.startswith("heldfit")} for k, d in arms["arms"].items()}, default=str)[:3000])
