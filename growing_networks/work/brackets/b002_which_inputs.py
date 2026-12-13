"""b002: let ANY input gate any hidden neuron, with an L1 penalty on gate weights; which inputs does the network pick?
Args: task N lam. Trains 4000 steps (no early stop, so the penalty has time to act), 10 seeds (200-209).
Reports: accuracy, share of total |gate weight| in each input group, versus the share expected by chance
(group size / inputs), and accuracy after cutting every gate weight below 0.05 * the largest one."""
import sys, json, os
import numpy as np
from data import *; from bnet import *
OUT = os.path.join(os.path.dirname(__file__), "b002_results.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
GROUPS = [("a",0,3),("op1",3,3),("b",6,3),("op2",9,3),("c",12,3),("shape",15,5)]
cases = [(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))] if len(sys.argv) > 3 else \
        [("B2", 12, 3e-4), ("B2", 12, 1e-3), ("B3", 20, 3e-4), ("B3", 20, 1e-3)]
for name, N, lam in cases:
    key = f"{name}|{N}|{lam}"
    if key in res: continue
    t = task(name); D_ = t["D"]
    groups = GROUPS[:4] if name == "B1" else (GROUPS[:5] if name == "B2" else GROUPS)
    rows = []
    for s in range(200, 210):
        n1, n2 = split(N)
        net = Net(D_, t["nout"], n1, n2, list(range(D_)), seed=s)
        fit(net, t["x"], t["y"], lr=0.03, max_steps=4000, wd_gate=lam, stop=False)
        acc = accuracy(net, t["x"], t["y"])
        W = net.Wg.detach().abs()
        share = {g: float(W[:, p:p+n].sum() / W.sum()) for g, p, n in groups}
        thr = 0.05 * W.max()
        kept = (W >= thr)
        keptshare = {g: float(kept[:, p:p+n].sum() / kept.sum()) for g, p, n in groups}
        with torch.no_grad():
            Wsave = net.Wg.data.clone(); net.Wg.data *= kept
            acc_cut = accuracy(net, t["x"], t["y"]); net.Wg.data = Wsave
        rows.append(dict(acc=acc, acc_cut=acc_cut, share=share, keptshare=keptshare, kept=int(kept.sum()), total=int(kept.numel())))
    chance = {g: n / sum(m for _, _, m in groups) for g, p, n in groups}
    med = lambda k: {g: float(np.median([r[k][g] for r in rows])) for g, _, _ in groups}
    res[key] = dict(task=name, N=N, lam=lam, acc_med=float(np.median([r["acc"] for r in rows])),
                    learned=sum(r["acc"] == 1.0 for r in rows), learned_after_cut=sum(r["acc_cut"] == 1.0 for r in rows),
                    share_med=med("share"), keptshare_med=med("keptshare"), chance=chance,
                    kept_med=float(np.median([r["kept"] for r in rows])), total=rows[0]["total"], rows=rows)
    json.dump(res, open(OUT, "w"), indent=1)
    r = res[key]; print(key, "learned", r["learned"], "after cut", r["learned_after_cut"], "share", {g: round(v, 2) for g, v in r["share_med"].items()}, "chance", {g: round(v, 2) for g, v in chance.items()}, "kept", r["kept_med"], "/", r["total"], flush=True)
