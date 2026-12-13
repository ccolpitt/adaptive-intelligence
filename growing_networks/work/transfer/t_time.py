import sys, torch
from tlib import *
g = sys.argv[1]; n = int(sys.argv[2])
torch.manual_seed(0)
net = Net(); L = Learner(game(g), net, yard(g), seed=0)
r = play(L, n)
print(g, r["seconds"], r["cross"], [(c["games"], round(c["score"],3)) for c in r["curve"][::max(1,len(r["curve"])//10)]], flush=True)
