"""pr003: held-back operator-and-number pairings on the calculator (a op b, 48 questions) and B1 (a op b, 27 questions).
Held back: every question whose operator index equals (b mod 3) -- calculator: (plus,0) (minus,1) (times,2) (plus,3) = 12 of 48;
B1: (plus,0) (minus,1) (times,2) = 9 of 27. Train on the rest until every trained question is right (Adam lr 0.03, <= 8000 steps),
then score the held-back questions (right = every answer node right). One hidden layer.
Arms: add / prod at the p005 smallest size (calc 8 / 4, B1 6 / 3) and at twice that; baselines (ROUND6): floor = always the commonest
trained answer; nearest = copy the answer of the nearest trained question by Hamming distance (ties = share of tied neighbours right).
Seeds 400-409. Command: taskset -c 3 .venv/bin/python growing_networks/work/products/pr003_held_back.py [--report]"""
import json, sys
import numpy as np
from common import *
OUT = os.path.join(HERE, "pr003_results.json")
SEEDS = list(range(400, 410))
SIZES = {"calc": {"add": 8, "prod": 4}, "B1": {"add": 6, "prod": 3}}


def held_mask(name, t):
    x = t["x"]
    if name == "calc":
        op = x[:, 4:7].argmax(1); b = x[:, 7:11].argmax(1)
    else:
        op = x[:, 3:6].argmax(1); b = x[:, 6:9].argmax(1)
    return op == (b % 3)


def baselines(t, held):
    x = t["x"]; ans = t["y"].argmax(1)
    tr = (~held).nonzero().squeeze(1); he = held.nonzero().squeeze(1)
    common = torch.bincount(ans[tr]).argmax()
    floor = float((ans[he] == common).float().mean())
    dist = torch.cdist(x[he], x[tr]); mn = dist.min(1, keepdim=True).values
    tied = dist <= mn + 1e-6
    right = ans[tr].unsqueeze(0) == ans[he].unsqueeze(1)
    near = float(((tied & right).sum(1).float() / tied.sum(1).float()).mean())
    return floor, near


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in ("calc", "B1"):
        t = load(name); held = held_mask(name, t); tr = ~held
        fl, nn = baselines(t, held)
        res[f"{name}|baselines"] = dict(floor=fl, nearest=nn, n_train=int(tr.sum()), n_held=int(held.sum()))
        print(name, res[f"{name}|baselines"], flush=True)
        for arm in ("add", "prod"):
            for tag, mult in (("small", 1), ("double", 2)):
                H = SIZES[name][arm] * mult
                for s in SEEDS:
                    key = f"{name}|{arm}_{tag}|{s}"
                    if key in res: continue
                    net = Net(t["D"], t["nout"], na=H if arm == "add" else 0, np_=H if arm == "prod" else 0, seed=s)
                    st, ok = fit(net, t["x"], t["y"], lr=0.03, max_steps=8000, train_idx=tr)
                    res[key] = dict(steps=st, learned=int(ok), held_acc=accuracy(net, t["x"], t["y"], held))
                    json.dump(res, open(OUT, "w"), indent=1)
                    print(key, res[key], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {}
    for name in ("calc", "B1"):
        b = res[f"{name}|baselines"]
        arms.setdefault("floor", {})[f"heldacc:{name}"] = [b["floor"]] * 10
        arms.setdefault("nearest", {})[f"heldacc:{name}"] = [b["nearest"]] * 10
        for arm in ("add", "prod"):
            for tag in ("small", "double"):
                rows = [res[f"{name}|{arm}_{tag}|{s}"] for s in SEEDS]
                arms.setdefault(f"{arm}_{tag}", {})[f"heldacc:{name}"] = [r["held_acc"] if r["learned"] else None for r in rows]
                arms[f"{arm}_{tag}"][f"learned:{name}"] = [r["learned"] for r in rows]
    out = protocol.report("pr003-held-back-products", {"arms": arms}, notes="heldacc = share of held-back questions with every answer node right, among runs that learned every trained question (others None).")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:3000])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
