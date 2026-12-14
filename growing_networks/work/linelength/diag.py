import sys, torch
from llib import *
kind=sys.argv[1]; seed=int(sys.argv[2])
torch.manual_seed(seed); net=LNet(kind)
Ls=[Learner(game(g),net,yard(g),seed=seed+i) for i,g in enumerate(("d44k2","d44k3"))]
Ls[1].opt=Ls[0].opt
clip=float(sys.argv[3]) if len(sys.argv)>3 else None
for L in Ls: L.clip=clip
if len(sys.argv)>4:
    for gr in Ls[0].opt.param_groups: gr['lr']=float(sys.argv[4])
for i in range(12):
    for L in Ls:
        for _ in range(10): L.selfplay_round()
    print(Ls[0].games,[round(L.score(count=False),3) for L in Ls],flush=True)
