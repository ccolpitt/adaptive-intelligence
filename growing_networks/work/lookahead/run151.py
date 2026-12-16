"""exp-151: how many moves ahead does a network see with one look?
usage: run151.py OUT.json NAME=CKPT[:CH] ...   (CKPT 'champion' or a state-dict path)
Position files: swarm/agents/lookahead/runs/pos_champion_13501.json, pos_random_13502.json."""
import sys, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/.worktrees/games/growing_networks/work/lookahead")
from lklib import *
import kmoves

R = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs"
sets = {"champion_reached": kmoves.load_rows([f"{R}/pos_champion_13501.json"]),
        "random_play": kmoves.load_rows([f"{R}/pos_random_13502.json"])}
out = {}
for spec in sys.argv[2:]:
    name, ck = spec.split("=")
    ch = 64
    if ":" in ck: ck, ch = ck.split(":"); ch = int(ch)
    if ck == "champion":
        net = champion_net()
    else:
        net = Net(ch, 2 * ch); sd = {k: v for k, v in torch.load(ck).items() if not k.startswith("wm.")}
        net.load_state_dict(sd); net.eval()

    def pick(ps, net=net):
        P = np.array([p for p, m in ps], dtype=np.uint64); M = np.array([m for p, m in ps], dtype=np.uint64)
        q = policy_scores(net, P, M); lg = legal_mask_arr(M)
        return [int(x) for x in np.where(lg, q, -1e9).argmax(1)]
    for sname, rows in sets.items():
        win, trap = kmoves.analyse(rows, pick)
        tab = kmoves.table(win, trap)
        tab["half_depth_k"] = kmoves.half_depth(tab)
        tab["n_positions"] = len(rows)
        out[f"{name}/{sname}"] = tab
json.dump(out, open(sys.argv[1], "w"), indent=1)
for key, tab in out.items():
    print(key, "n", tab["n_positions"], "half_depth_k", tab["half_depth_k"])
    print(" k  n  keeps_win chance fastest | trap j: n falls random")
    for k in range(1, 10):
        w = tab["win"][k]; t = tab["trap"][k]
        f = lambda x: "  -  " if x is None else f"{x:.3f}"
        print(f" {k} {w['n']:4d} {f(w['keeps_win'])} {f(w['chance'])} {f(w['fastest'])} | {t['n']:4d} {f(t['falls_in'])} {f(t['random_falls_in'])}")
