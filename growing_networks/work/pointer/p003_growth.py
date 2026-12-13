"""p003: a growth rule that may add either kind of neuron on a stall, scored on work.
Start with no hidden neuron. Train (Adam lr 0.03, full batch). When the loss has not fallen by 1% over 200 steps and some
question is wrong: 'choose' tries one new adding neuron and one new product neuron (each trained 150 steps on a copy) and keeps
the one with the larger (fall in loss) / (connections added); 'add' and 'prod' always add that kind (controls).
Work = steps x questions x connections per question, summed over every step including the trial steps.
Tasks P4V3 and P8V2 (one-hot pointer). Seeds 300-305. At most 24 hidden neurons and 12000 counted steps.
Command: taskset -c 4 .venv/bin/python growing_networks/work/pointer/p003_growth.py [--report]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnet import *
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p003_results.json")
SEEDS = list(range(300, 306))
TASKS = [(4, 3), (8, 2)]
MODES = ["choose", "add", "prod"]
WINDOW, DROP, TRIAL, MAXH, MAXSTEPS = 200, 0.01, 150, 24, 12000


def bce(net, x, tgt):
    return torch.nn.functional.binary_cross_entropy_with_logits(net(x), tgt)


def train_steps(net, opt, x, y, tgt, n, work, Q):
    """n steps; returns (mastered, steps_used)."""
    for s in range(1, n + 1):
        opt.zero_grad(); l = bce(net, x, tgt); l.backward(); opt.step()
        work[0] += Q * net.connections()
        if s % 25 == 0 and accuracy(net, x, y) == 1.0:
            return True, s
    return False, n


def run(t, mode, seed):
    x, y = t["x"], t["y"]; tgt = (y > 0).float(); Q = len(x)
    net = Net(t["D"], t["nout"], seed=seed)
    opt = torch.optim.Adam(net.parameters(), lr=0.03)
    work = [0]; steps = 0; losses = []; added = []; mastered = False; last_grow = 0
    while steps < MAXSTEPS:
        done, used = train_steps(net, opt, x, y, tgt, 25, work, Q); steps += used
        if done: mastered = True; break
        with torch.no_grad(): losses.append(float(bce(net, x, tgt)))
        if steps - last_grow >= WINDOW and len(losses) > WINDOW // 25 and losses[-1] > (1 - DROP) * losses[-1 - WINDOW // 25]:
            if net.H >= MAXH: break
            l0 = losses[-1]; c0 = net.connections()
            if mode == "choose":
                cands = []
                for kind in ("add", "prod"):
                    cand = grown(net, kind, seed=seed * 1000 + len(added))
                    o2 = torch.optim.Adam(cand.parameters(), lr=0.03)
                    ok, u = train_steps(cand, o2, x, y, tgt, TRIAL, work, Q); steps += u
                    with torch.no_grad(): l1 = float(bce(cand, x, tgt))
                    cands.append(((l0 - l1) / max(1, cand.connections() - c0), kind, cand, ok))
                best = max(cands, key=lambda c: c[0])
                net = best[2]; kind = best[1]
                if best[3]: added.append(kind); mastered = True; break
            else:
                kind = mode; net = grown(net, kind, seed=seed * 1000 + len(added))
            added.append(kind)
            opt = torch.optim.Adam(net.parameters(), lr=0.03); last_grow = steps; losses = []
    if not mastered:
        mastered = accuracy(net, x, y) == 1.0
    return dict(mastered=int(mastered), hidden=net.H, n_add=net.na, n_prod=net.np, conns=net.connections(),
                work=work[0], steps=steps, added="".join(a[0] for a in added))


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for (k, V) in TASKS:
        t = pointer_task(k, V); name = f"P{k}V{V}"
        for mode in MODES:
            for s in SEEDS:
                key = f"{name}|{mode}|{s}"
                if key in res: continue
                res[key] = run(t, mode, s)
                json.dump(res, open(OUT, "w"), indent=1)
                print(key, res[key], flush=True)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {m: {} for m in MODES}
    for (k, V) in TASKS:
        name = f"P{k}V{V}"
        for m in MODES:
            rows = [res[f"{name}|{m}|{s}"] for s in SEEDS]
            arms[m][f"mastered:{name}"] = [r["mastered"] for r in rows]
            arms[m][f"conns:{name}"] = [r["conns"] if r["mastered"] else None for r in rows]
            arms[m][f"work:{name}"] = [r["work"] if r["mastered"] else None for r in rows]
            arms[m][f"hidden:{name}"] = [r["hidden"] for r in rows]
            arms[m][f"share_prod:{name}"] = [(r["n_prod"] / r["hidden"]) if r["hidden"] else 0.0 for r in rows]
    out = protocol.report("p003-growth-chooses", {"arms": arms}, notes="share_prod = product neurons / hidden neurons at the end.")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:2000])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
