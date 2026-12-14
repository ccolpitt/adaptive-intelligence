import time, sys, torch
from llib import *
t=time.time()
for g in ("d44k2","d44k3","d44k4"): yard(g); print(g, "solve", round(time.time()-t,1), yard(g).N, flush=True)
for kind in ("plain","kin","rec","run","runk"):
    torch.manual_seed(0); net=LNet(kind); L=Learner(game("d44k3"),net,yard("d44k3"),seed=0)
    t=time.time(); r=tlib.play(L,640); print(kind, "640 games", round(time.time()-t,1), r["final"], sum(p.numel() for p in net.parameters()), flush=True)
