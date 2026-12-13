import sys, time, numpy as np
from splib import *
kind=sys.argv[1]
for H in (16,24):
  for lam in (0.003,0.01):
    for lg in (0.0,0.003,0.01):
        res=[]
        for seed in (100,101,102):
            Y, skill = make_tasks(kind, seed)
            net = Shared(6, Y.shape[1], H, "e_relu_gate_pen", seed, lam=lam, lam_g=lg)
            r = net.train(Y, max_steps=6000)
            fr = net.firing_report(skill)
            res.append((r["kept"], r["steps"], fr["share_per_question"], fr["share_union"], fr["charged_per_question"], fr["honest_per_question"], r["charged"]))
        a=np.array(res)
        print(kind,"H",H,"lam",lam,"lam_g",lg,"kept",a[:,0],"steps",a[:,1].astype(int),"perq %.3f union %.3f ch/q %.1f ho/q %.1f train %.2e"%tuple(a[:,2:].mean(0)),flush=True)
