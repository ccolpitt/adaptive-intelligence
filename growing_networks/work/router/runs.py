"""Shared-network runs for round seven: one function per method, each returns the same record."""
import numpy as np
import torch
from rlib import *


def record(net, Y, skill, comp, steps, extra=None):
    ok = net.acc_ok(Y, hard=True)
    oc = net.hard.sum(1).float()
    r = dict(kept=int(ok.sum()), H=net.H, open_share=float(oc.mean() / net.H), open_mean=float(oc.mean()), open_max=int(oc.max()),
             per_question=net.per_question_cost(), train_compute=float(comp), steps=int(steps),
             live=int(net.hard.any(0).sum()))
    r["ov_same"], r["ov_diff"] = overlap(net, skill)
    if extra:
        r.update(extra)
    return r


def run_open(Y, skill, H, act, seed, lr=0.03, max_steps=8000, useG=True):
    """Control: every gate open (a plain shared network with a shared answer neuron; no way to be silent)."""
    K = Y.shape[0]
    net = Shared(K, H, act, seed, use_G=useG)
    net.hard = torch.ones(K, H, dtype=torch.bool)
    out = train_shared(net, Y, lr=lr, max_steps=max_steps, fix_hard=True)
    return net, record(net, Y, skill, out["compute"], out["steps"])


def run_pen(Y, skill, H, act, seed, useG=False, lam=0.05, lr=0.03, stage1=3000, stage2=4000, warm=300, ramp=500, thr=0.0, greedy=False, hard_fwd=False, lr_s=0.03):
    """Penalty on a soft gate, then harden, then fine-tune the weights with the hard gates fixed until every task is right."""
    K = Y.shape[0]
    net = Shared(K, H, act, seed, use_G=useG)
    o1 = train_shared(net, Y, lr=lr, lam=lam, warm=warm, ramp=ramp, max_steps=stage1, stop_when_all=False, hard_fwd=hard_fwd, lr_s=lr_s)
    harden(net, thr)
    o2 = train_shared(net, Y, lr=lr, max_steps=stage2, fix_hard=True)
    comp = o1["compute"] + o2["compute"]
    ex = dict(stage1_steps=o1["steps"], stage2_steps=o2["steps"])
    if greedy and o2["done"]:
        comp += greedy_remove(net, Y)
    return net, record(net, Y, skill, comp, o1["steps"] + o2["steps"], ex)


def run_greedy(Y, skill, H, act, seed, lr=0.03, max_steps=8000, useG=True):
    """Train with every gate open until all tasks are right, then close gates one at a time per task while the task stays right."""
    K = Y.shape[0]
    net = Shared(K, H, act, seed, use_G=useG)
    net.hard = torch.ones(K, H, dtype=torch.bool)
    o = train_shared(net, Y, lr=lr, max_steps=max_steps, fix_hard=True)
    comp = o["compute"]
    if o["done"]:
        comp += greedy_remove(net, Y)
    return net, record(net, Y, skill, comp, o["steps"])


def search_size(fn, Y, skill, sizes, act, seed, **kw):
    """Smallest size in `sizes` at which all tasks are kept; failed sizes are charged to search_compute."""
    tot = 0.0
    last = None
    for H in sizes:
        net, r = fn(Y, skill, H, act, seed * 31 + H, **kw)
        tot += r["train_compute"]
        last = (net, r)
        if r["kept"] == Y.shape[0]:
            break
    net, r = last
    r = dict(r)
    r["search_compute"] = tot
    return net, r
