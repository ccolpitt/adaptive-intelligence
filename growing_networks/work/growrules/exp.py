"""growrules experiments. Usage:  python exp.py <name> [--seeds a b c] [--tag T]   (resumable; results/<name>[_T].json)
Names: gr01 gr02 gr03 gr04 (see register.py for the predictions, written before any of these ran at full size).
"""
import json, os, sys, time, copy, argparse
import numpy as np
from gr import *

RES = os.path.join(HERE, "results"); os.makedirs(RES, exist_ok=True)
KNOWN = {("calc", "a"): 8, ("calc", "p"): 4, ("B1", "a"): 6, ("B1", "p"): 3, ("B2", "a"): 16, ("B2", "p"): 8}   # J5, K5, L2 smallest fixed sizes
CAP = {("calc", "a"): 16, ("calc", "p"): 12, ("B1", "a"): 14, ("B1", "p"): 10, ("B2", "a"): 24, ("B2", "p"): 16}
PULL = float(os.environ.get('GR_PULL', '0.0001'))


def cap_for(task, kind):
    return CAP.get((task, kind), 16)


def policy_remove(net, t, name, seed):
    rng = np.random.default_rng(seed)
    if name == "R0":
        net = remove_neurons(net, t, "importance", 300, None, False, rng); net = remove_connections(net, t, 300, None, False, rng)
    elif name == "R1":
        net = remove_neurons(net, t, "importance", 300, None, False, rng); net = remove_connections(net, t, 0, None, False, rng)
    elif name == "R2":
        net = remove_neurons(net, t, "importance", 300, 1 / 3, False, rng); net = remove_connections(net, t, 300, 1 / 3, False, rng)
    elif name == "R3":
        net = remove_neurons(net, t, "importance", 300, None, True, rng); net = remove_connections(net, t, 300, None, True, rng)
    elif name in ("N_creation", "N_outgoing"):
        net = remove_neurons(net, t, name.split("_")[1], 300, None, False, rng)
    elif name == "N_importance":
        net = remove_neurons(net, t, "importance", 300, None, False, rng)
    else:
        raise ValueError(name)
    return net


def settle(net, t, opt, pull, extra=1500):
    """After the first fit with the steady pull on: keep training with the pull for `extra` steps (weights that reach zero are
    deleted), then, if some training question is wrong, train without the pull until all are right (at most 1500 steps)."""
    PHASE[0] = "remove"
    run_steps(net, opt, t, t.tr, extra, pull=pull, stop=False)
    net.refresh()
    ok = right_all(net, t, t.tr)
    if not ok:
        run_steps(net, opt, t, t.tr, 1500)
        ok = right_all(net, t, t.tr)
    return ok


def grown(task, kind, seed, holdout, wait=200, start="aligned", per_add=1, pull=0.0, cap_steps=None, wd=0.0):
    t = get_task(task, seed, holdout)
    net = new_net(t, kind, cap_for(task, kind), seed * 31 + 7)
    COST.update(grow=0.0, remove=0.0)
    cs = cap_steps or (8000 if wait <= 200 else 8000 + 16 * wait)
    info, opt = grow(net, t, wait=wait, start=start, per_add=per_add, pull=pull, cap_steps=cs, wd=wd)
    return t, net, opt, info


def rec(net, t, stage, extra=None):
    r = summary(net, t, extra); r["stage"] = stage
    r["grow_cost"] = COST["grow"]; r["remove_cost"] = COST["remove"]
    return r


# ----------------------------------------------------------------------------------------------- experiments
def run_gr01(task, kind, seed):
    """Grow (aligned, 4 candidates, wait 200, one at a time) then R1; plus the other removal policies from the same grown net (gr03);
    plus a fixed network of the known smallest size."""
    out = {}
    t, net, opt, info = grown(task, kind, seed, False)
    out["grow"] = rec(net, t, "grown", info)
    if info["fit"]:
        gc = COST["grow"]
        for pol in ("R1", "R2", "R3") + (("R0",) if seed % 2 == 0 or task != "B2" else ()):
            if task == "B2" and pol in ("R0", "R2"): continue
            COST["remove"] = 0.0
            n2 = policy_remove(copy.deepcopy(net), t, pol, seed)
            out[pol] = rec(n2, t, pol)
    return out


def run_fixed(task, kind, seed, n):
    t = get_task(task, seed, False)
    COST.update(grow=0.0, remove=0.0)
    net = fixed_net(t, kind, n, seed * 31 + 7)
    info, _ = train_fixed(net, t, 6000)
    return {"fixed": rec(net, t, "fixed", info)}


def run_gr02(task, kind, seed, variant):
    """Choices of finding O2: start, one against three at a time, order of removal. Same removal policy (neurons only, R1 for connections)."""
    kw = dict(aligned_1={}, random_1=dict(start="random"), aligned_3=dict(per_add=3), random_3=dict(start="random", per_add=3))
    out = {}
    if variant in kw:
        t, net, opt, info = grown(task, kind, seed, False, **kw[variant])
        out["grow"] = rec(net, t, "grown", info)
        if info["fit"]:
            COST["remove"] = 0.0
            n2 = policy_remove(copy.deepcopy(net), t, "R1", seed)
            out["R1"] = rec(n2, t, "R1")
    else:   # removal orders on the same grown network (random start and wait 100 so that surplus neurons exist)
        t, net, opt, info = grown(task, kind, seed, False, start="random", per_add=2, wait=100)
        out["grow"] = rec(net, t, "grown", info)
        if info["fit"]:
            for o in ("N_importance", "N_creation", "N_outgoing"):
                COST["remove"] = 0.0
                n2 = policy_remove(copy.deepcopy(net), t, o, seed)
                out[o] = rec(n2, t, o)
    return out


def run_gr04(task, kind, seed, variant):
    out = {}
    if variant == "fixed20":
        t = get_task(task, seed, True)
        COST.update(grow=0.0, remove=0.0)
        net = fixed_net(t, kind, 20, seed * 31 + 7, cap=20)
        info, _ = train_fixed(net, t, 6000)
        out["grown"] = rec(net, t, "fixed20", info)
        out["floor"] = t.floor
        return out
    import re
    m = re.match(r"^decay([0-9.]+)_w(\d+)$", variant)
    wait = int(m.group(2)) if m else (1000 if "w1000" in variant else 200)
    pull = PULL if variant.startswith(("pull", "post")) else 0.0
    gpull = pull if variant.startswith("pull") else 0.0
    wd = float(m.group(1)) if m else (0.01 if variant.startswith("decay") else 0.0)
    t, net, opt, info = grown(task, kind, seed, True, wait=wait, pull=gpull, wd=wd)
    out["floor"] = t.floor
    out["grown"] = rec(net, t, "grown", info)
    if info["fit"]:
        if pull:
            COST["remove"] = 0.0
            ok = settle(net, t, opt, pull)
            out["settled"] = rec(net, t, "settled", dict(ok=int(ok)))
        COST["remove"] = 0.0
        n2 = policy_remove(copy.deepcopy(net), t, "R1", seed)
        out["R1"] = rec(n2, t, "R1")
    return out


JOBS = {}
for task, kind in KNOWN:
    JOBS[("gr01", task, kind)] = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name"); ap.add_argument("--seeds", type=int, nargs="*"); ap.add_argument("--tag", default="")
    ap.add_argument("--tasks", nargs="*"); ap.add_argument("--kinds", nargs="*")
    ap.add_argument("--variants", nargs="*")
    a = ap.parse_args()
    path = os.path.join(RES, a.name + (("_" + a.tag) if a.tag else "") + ".json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    seeds = a.seeds
    jobs = []
    if a.name == "gr01":
        for task, kind in KNOWN:
            if (a.tasks and task not in a.tasks) or (a.kinds and kind not in a.kinds): continue
            for s in seeds:
                jobs.append((f"{task}|{kind}|{s}", lambda task=task, kind=kind, s=s: run_gr01(task, kind, s)))
            for sz, nm in ((KNOWN[(task, kind)], "known"), (KNOWN[(task, kind)] - 1, "below")):
                if nm == "below" and task == "B2": continue
                for s in seeds:
                    jobs.append((f"fixed_{nm}|{task}|{kind}|{s}", lambda task=task, kind=kind, s=s, sz=sz: run_fixed(task, kind, s, sz)))
    elif a.name == "gr02":
        for task, kind in (("calc", "p"), ("B1", "p"), ("B1", "a")):
            if (a.tasks and task not in a.tasks) or (a.kinds and kind not in a.kinds): continue
            for v in (a.variants or ["aligned_1", "random_1", "aligned_3", "random_3", "orders"]):
                for s in seeds:
                    jobs.append((f"{v}|{task}|{kind}|{s}", lambda task=task, kind=kind, s=s, v=v: run_gr02(task, kind, s, v)))
    elif a.name == "gr05":
        for v in (a.variants or ["decay0.01_w1000", "decay0.03_w1000", "decay0.1_w1000", "decay0.03_w3000", "decay0.1_w3000"]):
            for s in seeds:
                jobs.append((f"{v}|sumdiff|a|{s}", lambda s=s, v=v: run_gr04("sumdiff", "a", s, v)))
    elif a.name == "gr04":
        combos = [(t, k) for t in ("sumdiff", "compare", "calc", "B1", "B2") for k in "ap" if not (t in ("sumdiff", "compare") and k == "p")]
        for task, kind in combos:
            if (a.tasks and task not in a.tasks) or (a.kinds and kind not in a.kinds): continue
            for v in (a.variants or ["fixed20", "grow_w200", "grow_w1000", "pull_w200", "pull_w1000", "decay_w200", "decay_w1000", "post_w200"]):
                for s in seeds:
                    jobs.append((f"{v}|{task}|{kind}|{s}", lambda task=task, kind=kind, s=s, v=v: run_gr04(task, kind, s, v)))
    n = 0; t0 = time.time()
    for key, fn in jobs:
        if key in res: continue
        t1 = time.time()
        res[key] = fn(); res[key]["_secs"] = round(time.time() - t1, 1)
        json.dump(res, open(path, "w"))
        n += 1
        print(key, "%.1fs" % res[key]["_secs"], {k: (v.get("hidden"), v.get("conns"), v.get("held")) if isinstance(v, dict) else v for k, v in res[key].items() if k != "_secs"}, flush=True)
    print("done", n, "new runs in %.0fs" % (time.time() - t0))


if __name__ == "__main__":
    main()
