"""tuning only (seeds 100, 101): can the mixture-of-parts task vector be trained at all? tries initial spread of the mixture logits and temperature."""
import sys, numpy as np, torch
import inst, e4_structure as e
tasks = inst.logic_family(inst.BASES4, 4, True, 11)
for a_sc, tau in ((2.0, 0.3), (2.0, 1.0), (1.0, 1.0)):
    for seed in (100, 101):
        ho, tr = inst.split(tasks, 30, seed, n_train=114); order = tr + ho
        net = inst.Net("parts", [t.code for t in order], seed, H=48, k=8, n_free=len(order), n_parts=8, tau=tau, a_sc=a_sc)
        X, Y, tid, w = inst.pack(tr); r = inst.train(net, X, Y, tid, w, len(order), steps=2000, min_steps=0)
        print(a_sc, tau, seed, "learned", int((r["acc"][:len(tr)] == 1).sum()), "steps", r["steps"], flush=True)
