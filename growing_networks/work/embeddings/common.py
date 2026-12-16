"""common.py (20261216, embeddings): curriculum, arms, per-run summaries shared by the experiment scripts."""
import sys, os, json, time; sys.dont_write_bytecode = True
import numpy as np, torch
import emb

CUR = ("copy not and or same different and3 or3 and4 or4 none3 count2 count3 majority3 exactly_two3 count4 n_plus_one plus_two plus_three minus_one minus_two "
       "n_equal n_less n_max n_compare n_add n_sub abs_diff n_mul diff_at_least_2 within_one add3 sub3 addsub mul_add max3 rank_of_first").split()
ARMS = dict(base=dict(d0=8, dmax=8), d2=dict(d0=2, dmax=2), grow_d=dict(d0=2, dmax=8, grow_d=True), tied=dict(d0=8, dmax=8, tied=True),
            grow_tied=dict(d0=2, dmax=8, grow_d=True, tied=True), frozen=dict(d0=8, dmax=8, train_emb=False), decay=dict(d0=8, dmax=8, wd_emb=0.01),
            pull=dict(d0=8, dmax=8, pull=0.1))


def eff_params(net, tasks):
    """memory: numbers kept = vectors of symbols and words + hidden weights + answer weights of answer symbols that occur (rows of unused symbols excluded)."""
    ans = sorted({int(a) for t in tasks for a in t["classes"]}); H = net.H
    n = net.E.numel() + net.Ew.numel() + net.Wx.numel() + net.Wz.numel() + net.b.numel()
    return n + (net.Wp.numel() if net.tied else len(ans) * H)


def summarize(L, r, tasks, info):
    held = []
    for t in tasks:
        if len(t["xh"]):
            maj = torch.bincount(t["yh"]).max().item() / len(t["yh"]); held.append((r["held"][t["name"]], maj, t["name"]))
    expo_new = sum(r["expo"][t["name"]] * t["ntr"] for t in tasks)
    out = dict(all_ok=float(r["all_ok"]), n_right=r["n_right"], H=r["H"], d=r["d"], parked=r["parked"], expo_new=expo_new, expo_all=r["expo_all"], ledger=r["ledger_total"],
               seconds=r["seconds"], params=eff_params(L.net, tasks), steps={k: v for k, v in r["expo"].items()},
               held_mean=float(np.mean([h[0] for h in held])), held_maj=float(np.mean([h[1] for h in held])), held_each={h[2]: h[0] for h in held},
               slips=sum(l["slips"] for l in r["log"]))
    out["held_above_maj"] = out["held_mean"] - out["held_maj"]
    return out


def run_sep(tasks, info, seed, hp):
    """one separate network per task: no instruction, only its task's symbols and answer neurons; same growth rule, same learning rate, d = 8."""
    tot = dict(expo_new=0, expo_all=0, ledger=0.0, seconds=0.0, params=0, ok=0, held=[], steps={})
    for t in tasks:
        L = emb.Learner([t], info, seed, dict(hp, use_instr=False, tied=False, grow_d=False, d0=8, dmax=8)); r = L.run()
        tot["expo_new"] += r["expo"][t["name"]] * t["ntr"]; tot["expo_all"] += r["expo_all"]; tot["ledger"] += r["ledger_total"]; tot["seconds"] += r["seconds"]
        net = L.net; used = len(t["insyms"]) + len(t["classes"]); H = net.H
        tot["params"] += used * net.d + H * int((t["x"][0] >= 0).sum()) * net.d + H + len(t["classes"]) * H
        tot["ok"] += int(r["all_ok"]); tot["steps"][t["name"]] = r["expo"][t["name"]]
        if len(t["xh"]): tot["held"].append(r["held"][t["name"]])
    return tot
