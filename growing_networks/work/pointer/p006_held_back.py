"""p006: held-back combinations on the pointer task, V=3. For pointer j the value h_j = j mod 3 is held back: every question
whose named item has value h_j is left out of training (a third of all questions). Train on the rest until every trained
question is right (Adam lr 0.03, <= 4000 steps), then score the held-back ones (a question is right when every answer node is).
Arms: add / gate / prod (one-hot pointer, size = the p001 smallest and twice that), attn_softmax and attn_sigmoid (d=3, code pointer).
Baselines (ROUND6): floor = always give the commonest trained answer; nearest = copy the answer of the nearest trained question
(Hamming distance on the inputs; ties counted as the share of tied neighbours that are right).
Tasks k=4 (all arms) and k=8 (attention only and the baselines; flat nets at k=8 with 52488 questions are too slow on one core).
Seeds 400-409. Command: taskset -c 4 .venv/bin/python growing_networks/work/pointer/p006_held_back.py [--report]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnet import *
from attn import Attn
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "p006_results.json")
SEEDS = list(range(400, 410))
V = 3


def held_mask(t):
    h = t["ptr"] % V
    return torch.tensor(t["ans"] == h)


def baselines(t, held):
    x = t["x"]; y_ans = t["ans"]
    tr = (~held).nonzero().squeeze(1); he = held.nonzero().squeeze(1)
    common = np.bincount(y_ans[tr.numpy()], minlength=V).argmax()
    floor = float((y_ans[he.numpy()] == common).mean())
    xt = x[tr]; ans_tr = torch.tensor(y_ans[tr.numpy()])
    correct = 0.0
    for i in range(0, len(he), 500):
        xb = x[he[i:i + 500]]
        dist = torch.cdist(xb, xt)                       # euclidean on 0/1 inputs ranks like Hamming
        mn = dist.min(1, keepdim=True).values
        tied = (dist <= mn + 1e-6)
        right = (ans_tr.unsqueeze(0) == torch.tensor(y_ans[he[i:i + 500].numpy()]).unsqueeze(1))
        correct += float(((tied & right).sum(1).float() / tied.sum(1).float()).sum())
    return floor, correct / len(he)


def smallest_sizes():
    r = json.load(open(os.path.join(HERE, "p001_results.json")))
    return {a: r.get(f"P4V3|{a}", {}).get("smallest") or 16 for a in ("add", "gate", "prod")}


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    sm = smallest_sizes()
    for k in (4, 8):
        t1 = pointer_task(k, V); tc = pointer_task(k, V, code=True)
        held = held_mask(t1); tr = ~held
        fl, nn = baselines(t1, held)
        res[f"k{k}|baselines"] = dict(floor=fl, nearest=nn, n_train=int(tr.sum()), n_held=int(held.sum()))
        print(k, res[f"k{k}|baselines"], flush=True)
        arms = [("attn_softmax", 3, "d3"), ("attn_sigmoid", 3, "d3")]
        if k == 4:
            for a in ("add", "gate", "prod"):
                arms += [(a, sm[a], "small"), (a, 2 * sm[a], "double")]
        for arm, size, tag in arms:
            for s in SEEDS:
                key = f"k{k}|{arm}|{tag}|{s}"
                if key in res: continue
                if arm.startswith("attn"):
                    net = Attn(k, V, 3, size, arm.split("_")[1], seed=s); t = tc
                else:
                    t = t1; D, no, gc = t["D"], t["nout"], t["gate"]
                    net = (Net(D, no, na=size, seed=s) if arm == "add" else Net(D, no, ng=size, gate_cols=gc, seed=s) if arm == "gate"
                           else Net(D, no, np_=size, seed=s))
                st, ok = fit(net, t["x"], t["y"], lr=0.03, max_steps=4000, train_idx=tr)
                res[key] = dict(steps=st, learned=int(ok), held_acc=accuracy(net, t["x"], t["y"], held), train_acc=accuracy(net, t["x"], t["y"], tr))
                json.dump(res, open(OUT, "w"), indent=1)
                print(key, res[key], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {}
    for k in (4, 8):
        b = res[f"k{k}|baselines"]
        arms.setdefault("floor", {})[f"heldacc:k{k}"] = [b["floor"]] * 10
        arms.setdefault("nearest", {})[f"heldacc:k{k}"] = [b["nearest"]] * 10
        keys = sorted({kk.split("|")[1] + "|" + kk.split("|")[2] for kk in res if kk.startswith(f"k{k}|") and "baselines" not in kk})
        for ak in keys:
            arm, size = ak.split("|")
            rows = [res[f"k{k}|{ak}|{s}"] for s in SEEDS if f"k{k}|{ak}|{s}" in res]
            name = arm if arm.startswith("attn") else f"{arm}_{size}"
            arms.setdefault(name, {})[f"heldacc:k{k}"] = [r["held_acc"] if r["learned"] else None for r in rows]
            arms[name][f"learned:k{k}"] = [r["learned"] for r in rows]
    out = protocol.report("p006-held-back-pairings", {"arms": arms}, notes="heldacc = share of held-back questions with every answer node right, among runs that learned every trained question (others None).")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:2500])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
