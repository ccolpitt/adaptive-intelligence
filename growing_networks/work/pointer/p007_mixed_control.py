"""p007 (control for p002, no penalty): given both adding and product neurons and a cost on connections (L1 penalty on every weight), which does the
network keep? Mixed net: 8 adding + 8 product neurons, trained 3000 steps (no early stop) with an L1 penalty, then
neurons are removed one by one (the least harmful first) while every question stays right; the kept neurons are counted
by kind. Tasks P4V3 and P8V2 (one-hot pointer). Seeds 200-209. L1 in {0.0003, 0.001}.
Command: taskset -c 4 .venv/bin/python growing_networks/work/pointer/p007_mixed_control.py [--report]"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pnet import *
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p007_results.json")
SEEDS = list(range(200, 210))
TASKS = [(4, 3), (8, 2)]
L1S = [0.0]
NA = NP = 8


def prune(net, x, y):
    """Greedy: mask out neurons while every question is still right. Returns the kept indices."""
    H = net.H
    keep = list(range(H))
    while True:
        best = None
        for i in keep:
            net.mask[:] = 0.0
            net.mask[[j for j in keep if j != i]] = 1.0
            if accuracy(net, x, y) == 1.0:
                # prefer to remove the neuron with the smallest outgoing weight
                w = float(net.Wo[:, i].abs().max())
                if best is None or w < best[0]: best = (w, i)
        if best is None: break
        keep.remove(best[1])
    net.mask[:] = 0.0; net.mask[keep] = 1.0
    return keep


def main():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for (k, V) in TASKS:
        t = pointer_task(k, V); name = f"P{k}V{V}"
        for l1 in L1S:
            for s in SEEDS:
                key = f"{name}|{l1}|{s}"
                if key in res: continue
                net = Net(t["D"], t["nout"], na=NA, np_=NP, seed=s)
                fit(net, t["x"], t["y"], lr=0.03, max_steps=3000, l1=l1, stop=False)
                acc0 = accuracy(net, t["x"], t["y"])
                keep = prune(net, t["x"], t["y"]) if acc0 == 1.0 else []
                kept_add = sum(1 for i in keep if i < NA); kept_prod = sum(1 for i in keep if i >= NA)
                # connections of the kept network (dense per kept neuron)
                conns = kept_add * (t["D"] + 1) + kept_prod * (2 * (t["D"] + 1) + 1) + t["nout"] * (len(keep) + 1)
                res[key] = dict(acc_before_prune=acc0, kept_add=kept_add, kept_prod=kept_prod, conns=conns,
                                alive_weights_add=int((net.Wa.abs() > 0.05).sum()), alive_weights_prod=int((net.U.abs() > 0.05).sum() + (net.V_.abs() > 0.05).sum()))
                json.dump(res, open(OUT, "w"), indent=1)
                print(key, res[key], flush=True)


def report():
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../swarm"))); import protocol
    res = json.load(open(OUT)); arms = {"kept_add": {}, "kept_prod": {}, "control": {}}
    for (k, V) in TASKS:
        for l1 in L1S:
            rows = [res[f"P{k}V{V}|{l1}|{s}"] for s in SEEDS]
            arms["kept_add"][f"kept:P{k}V{V}:l1={l1}"] = [r["kept_add"] if r["acc_before_prune"] == 1.0 else None for r in rows]
            arms["kept_prod"][f"kept:P{k}V{V}:l1={l1}"] = [r["kept_prod"] if r["acc_before_prune"] == 1.0 else None for r in rows]
            arms["control"][f"acc:P{k}V{V}:l1={l1}"] = [r["acc_before_prune"] for r in rows]
    out = protocol.report("p007-mixed-no-penalty", {"arms": arms}, notes="kept = neurons left after greedy removal while every question stays right (runs that did not learn everything under the penalty give None).")
    print(out["verdict"]); print(json.dumps(out["judge"], indent=0)[:2000])


if __name__ == "__main__":
    report() if "--report" in sys.argv else main()
