"""b004: tasks it has not seen. Hold back every question whose operator pair is (op1, op2) = (h1, h2), train on the rest
(B2 or B3 questions) until all trained questions are right (max 8000 steps), then score the held-back questions.
Args: task N h1 h2.  Seeds 400-409, add vs gate (gate from operators and shape).
Floor: accuracy on the held-back questions of always answering the most frequent training answer."""
import sys, json, os
import numpy as np
from data import *; from bnet import *
name, N, h1, h2 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OUT = os.path.join(os.path.dirname(__file__), "b004_results.json")
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
key = f"{name}|{N}|{h1}{h2}"
t = task(name)
items = t["items"]
op1 = torch.tensor([i["op1"] for i, _, _ in items]); op2 = torch.tensor([i["op2"] for i, _, _ in items])
held = (op1 == h1) & (op2 == h2)
train = ~held
ans = t["y"].argmax(1)
freq = torch.bincount(ans[train]).argmax()
floor = float((ans[held] == freq).float().mean())
out = {}
for arm in ["add", "gate"]:
    rows = []
    for s in range(400, 410):
        n1, n2 = split(N)
        net = Net(D, t["nout"], n1, n2, t["gate"] if arm == "gate" else None, seed=s)
        st, ok = fit(net, t["x"], t["y"], lr=0.03, max_steps=8000, train_mask=train)
        rows.append(dict(train_ok=ok, steps=st, held_acc=accuracy(net, t["x"], t["y"], held), train_acc=accuracy(net, t["x"], t["y"], train)))
    out[arm] = rows
    ok = [r for r in rows if r["train_ok"]]
    print(key, arm, "trained fully", len(ok), "of 10; held-back accuracy (runs that trained fully) median",
          float(np.median([r["held_acc"] for r in ok])) if ok else None, "max", max([r["held_acc"] for r in ok]) if ok else None,
          "all runs median", float(np.median([r["held_acc"] for r in rows])), "floor", round(floor, 3), "held", int(held.sum()), flush=True)
res[key] = dict(out=out, floor=floor, held=int(held.sum()))
json.dump(res, open(OUT, "w"), indent=1)
