"""pr002: why did the growth rule choose badly, and which better test works?
Same loop as p003 (start with no hidden neuron, Adam lr 0.03 full batch; on a stall -- loss fell < 1% in 200 steps and a question is
wrong -- add one neuron; <= 24 hidden, <= 12000 counted steps; work = steps x questions x connections incl. trial steps).
Rules: add (always adding), prod (always product), and 'choose' rules that train a copy with each kind for a trial and keep the better:
  s0  trial 150 steps, score = loss fall / connections added          (the p003 rule)
  s1  trial 600 steps, same score                                      (train longer before judging)
  s2  trial 150 steps, score = loss fall / (trial work of that copy: steps x Q x total connections)   (fall per unit of work)
  s3  trial 150 steps, score = loss fall, cost ignored                 (control: what the cost term does)
Tasks P8V2, calc, B1; seeds 500-509.
Command: taskset -c 3 .venv/bin/python growing_networks/work/products/pr002_growth.py [--report]"""
import json, sys
import numpy as np
from common import *
OUT = os.path.join(HERE, "pr002_results.json")
SEEDS = list(range(500, 510))
TASKS = os.environ.get("TASKS", "B1,calc,P8V2").split(",")
MODES = ["add", "prod", "s0", "s1", "s2", "s3"]
TRIAL = {"s0": 150, "s1": 600, "s2": 150, "s3": 150}
WINDOW, DROP, MAXH, MAXSTEPS = 200, 0.01, 24, 12000


def bce(net, x, tgt):
    return torch.nn.functional.binary_cross_entropy_with_logits(net(x), tgt)


def train_steps(net, opt, x, y, tgt, n, work, Q):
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
            if mode in TRIAL:
                cands = []
                for kind in ("add", "prod"):
                    cand = grown(net, kind, seed=seed * 1000 + len(added))
                    o2 = torch.optim.Adam(cand.parameters(), lr=0.03)
                    w0 = work[0]
                    ok, u = train_steps(cand, o2, x, y, tgt, TRIAL[mode], work, Q); steps += u
                    with torch.no_grad(): l1 = float(bce(cand, x, tgt))
                    fall = l0 - l1
                    sc = {"s0": fall / max(1, cand.connections() - c0), "s1": fall / max(1, cand.connections() - c0),
                          "s2": fall / max(1, work[0] - w0), "s3": fall}[mode]
                    cands.append((sc, kind, cand, ok))
                best = max(cands, key=lambda c: c[0])
                net, kind = best[2], best[1]
                if best[3]: added.append(kind); mastered = True; break
            else:
                kind = mode; net = grown(net, kind, seed=seed * 1000 + len(added))
            added.append(kind)
            opt = torch.optim.Adam(net.parameters(), lr=0.03); last_grow = steps; losses = []
    if not mastered: mastered = accuracy(net, x, y) == 1.0
    return dict(mastered=int(mastered), hidden=net.H, n_add=net.na, n_prod=net.np, conns=net.connections(),
                work=work[0], steps=steps, added="".join(a[0] for a in added))


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in TASKS:
        t = load(name)
        for mode in MODES:
            for s in SEEDS:
                key = f"{name}|{mode}|{s}"
                if key in res: continue
                res[key] = run(t, mode, s)
                json.dump(res, open(OUT, "w"), indent=1)
                print(key, res[key], flush=True)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {m: {} for m in MODES}
    for name in TASKS:
        for m in MODES:
            rows = [res[f"{name}|{m}|{s}"] for s in SEEDS]
            arms[m][f"mastered:{name}"] = [r["mastered"] for r in rows]
            arms[m][f"conns:{name}"] = [r["conns"] if r["mastered"] else None for r in rows]
            arms[m][f"work:{name}"] = [r["work"] if r["mastered"] else None for r in rows]
            arms[m][f"hidden:{name}"] = [r["hidden"] if r["mastered"] else None for r in rows]
            arms[m][f"share_prod:{name}"] = [(r["n_prod"] / r["hidden"]) if r["hidden"] else 0.0 for r in rows]
    out = protocol.report("pr002-growth-tests", {"arms": arms}, notes="share_prod = product neurons / hidden neurons at the end.")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:3000])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
