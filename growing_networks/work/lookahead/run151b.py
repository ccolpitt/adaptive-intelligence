"""exp-151b: depth test restricted to positions that are hard for a program one ply too shallow.
usage: run151b.py OUT.json NAME=CKPT[:CH] ...    (first call also writes the hardness marks next to the position files)"""
import sys, json, os
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
from lklib import *
import kmoves

R = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs"
sets = {}
for name, f in (("champion_reached", "pos_champion_13501"), ("random_play", "pos_random_13502")):
    hp = f"{R}/{f}_hard.json"
    if os.path.exists(hp):
        rows = json.load(open(hp))["rows"]
    else:
        rows = kmoves.add_hardness(kmoves.load_rows([f"{R}/{f}.json"]))
        json.dump({"rows": rows}, open(hp, "w"))
    sets[name] = rows
out = {}
for spec in sys.argv[2:]:
    name, ck = spec.split("="); ch = 64
    if ":" in ck: ck, ch = ck.split(":"); ch = int(ch)
    if ck == "champion":
        net = champion_net()
    else:
        net = Net(ch, 2 * ch); net.load_state_dict({k: v for k, v in torch.load(ck).items() if not k.startswith("wm.")}); net.eval()

    def pick(ps, net=net):
        P = np.array([p for p, m in ps], dtype=np.uint64); M = np.array([m for p, m in ps], dtype=np.uint64)
        q = policy_scores(net, P, M); lg = legal_mask_arr(M)
        return [int(x) for x in np.where(lg, q, -1e9).argmax(1)]
    for sname, rows in sets.items():
        win, trap = kmoves.analyse_hard(rows, pick)
        tab = kmoves.table(win, trap); out[f"{name}/{sname}"] = tab
json.dump(out, open(sys.argv[1], "w"), indent=1)
for key, tab in out.items():
    print(key)
    print(" k  n_hard keeps_win chance | trap j: n_hard falls random")
    f = lambda x: "  -  " if x is None else f"{x:.3f}"
    for k in range(1, 10):
        w = tab["win"][k]; t = tab["trap"][k]
        print(f" {k} {w['n']:5d} {f(w['keeps_win'])} {f(w['chance'])} | {t['n']:5d} {f(t['falls_in'])} {f(t['random_falls_in'])}")
