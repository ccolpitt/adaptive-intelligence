import sys,time
sys.path.insert(0,'/local/home/cmcol/projects/adaptive-intelligence/.worktrees/perception')
import numpy as np, torch
from perception import binding as B
trp,hp=B.pairs_from(4,4,3)
X,Y=B.make_one(500,np.random.default_rng(1),[(k,c,-1) for k,c in trp])
for arm in "ASPREG":
    t=time.time(); net=B.train(arm,X,Y,[4,4],1,30); 
    print(arm,time.time()-t, B.evaluate(net,X[:100],Y[:100]), flush=True)
    print(B.read_inputs(net,X[:50],Y[:50]))
