"""s007: a shared NUMBER output channel. Six tasks answer with a small number (0..6) on the SAME
7 output nodes (one node per value; answer = the node with the largest logit; loss = cross-entropy
over the 7 nodes): add (a+b), one_more (a+1), double (2a), max, min, abs_diff (|a-b|).
Question channel: two numbers 0..3 as 3-node thermometer codes (+1/-1), 6 nodes; a task with one
number leaves the second number's three nodes at 0 (absent). Arms: as in sio.py (sep = a separate set
of 7 output nodes per task, the control). Related tasks: add and one_more (one_more = add with b=1),
add and double (double = add with b=a); do related tasks share nodes?

Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e6_numberout.py [--table | --register | --report]
"""
import argparse, itertools, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio
from swarm import protocol

EID = "s007-shared-number-output"
OUT = HERE / "e6_runs.jsonl"
NOUT = 7
NAMES = ["add", "one_more", "double", "max", "min", "abs_diff"]
FUNC = {"add": lambda a, b: a + b, "one_more": lambda a, b: a + 1, "double": lambda a, b: 2 * a,
        "max": max, "min": min, "abs_diff": lambda a, b: abs(a - b)}
ONE_NUMBER = {"one_more", "double"}
ARMS = ["sep", "inputs", "gate", "gates", "vector", "vectors", "hgates"]
SIZES = [6, 8, 12, 16, 24]
SEEDS = list(range(10))


def data():
    X, Y, I, W = [], [], [], []
    for ti, nm in enumerate(NAMES):
        pairs = [(a, 0) for a in range(4)] if nm in ONE_NUMBER else list(itertools.product(range(4), range(4)))
        for a, b in pairs:
            row = [0.0] * 3 + sio._therm(a) + ([0.0] * 3 if nm in ONE_NUMBER else sio._therm(b))
            X.append(row); Y.append(FUNC[nm](a, b)); I.append(ti); W.append(1.0 / len(pairs))
    return (torch.tensor(X, dtype=torch.float32), torch.tensor(Y), torch.tensor(I), torch.tensor(W, dtype=torch.float32))


class NetN(sio.Net):
    def __init__(self, arm, n_tasks, seed, hid):
        super().__init__(arm, n_tasks, seed, hid=hid)
        g = torch.Generator().manual_seed(seed + 77)
        cols = NOUT * (n_tasks if arm == "sep" else 1)
        self.p["W2"] = (torch.randn(hid, cols, generator=g) / hid ** 0.5).requires_grad_(True)

    def forward(self, X, tid, hard=False):
        if self.arm == "inputs":
            X = torch.cat([X, torch.nn.functional.one_hot(tid, self.T).float()], 1)
        h = torch.tanh(X @ self.p["W1"] + self.p["b1"])
        gm = self.gates(tid)
        if gm is not None:
            if hard:
                gm = (gm.abs() > 0.5).float() * (1.0 if self.arm in ("gate", "vector", "hgate") else torch.sign(gm))
            h = h * gm
        logits = h @ self.p["W2"]
        if self.arm == "sep":
            idx = tid[:, None] * NOUT + torch.arange(NOUT)[None]
            logits = logits.gather(1, idx)
        return logits, gm

    def fwd_count(self, X, tid, gm):
        nnz = (X != 0).sum(1).float() + (1 if self.arm == "inputs" else 0)
        on = torch.ones(len(tid), self.H) if gm is None else (gm.abs() > 0.5).float()
        per_q = (on * (nnz[:, None] + NOUT)).sum(1)
        if gm is not None: per_q = per_q + on.sum(1)
        return float(per_q.sum())


def acc_by_task(logits, y, tid, T):
    ok = (logits.argmax(1) == y).float()
    return torch.zeros(T).index_add_(0, tid, ok) / torch.bincount(tid, minlength=T).float()


def run(arm, H, seed, max_steps=1500):
    X, Y, tid, w = data(); T = len(NAMES)
    net = NetN(arm, T, seed, H)
    opt = torch.optim.Adam(list(net.p.values()), lr=0.1)
    compute = 0.0; steps = 0
    for step in range(1, max_steps + 1):
        out, gm = net.forward(X, tid)
        if gm is not None:
            with torch.no_grad(): oh, gh = net.forward(X, tid, hard=True)
            acc = acc_by_task(oh, Y, tid, T); compute += net.fwd_count(X, tid, gh)
        else:
            acc = acc_by_task(out.detach(), Y, tid, T)
        if bool((acc == 1).all()): break
        loss = (torch.nn.functional.cross_entropy(out, Y, reduction="none") * w).sum() / T
        compute += 3 * net.fwd_count(X, tid, gm.detach() if gm is not None else None) + net.gate_cost(tid)
        opt.zero_grad(); loss.backward(); opt.step(); steps = step
    with torch.no_grad():
        out, _ = net.forward(X, tid, hard=True)
        acc = acc_by_task(out, Y, tid, T)
        base = per_task_loss(out, Y, tid, T)
        used = np.zeros((T, H), dtype=bool); w2 = net.p["W2"].detach().clone()
        for v in range(H):
            net.p["W2"][v] = 0
            o2, _ = net.forward(X, tid, hard=True)
            used[:, v] = (per_task_loss(o2, Y, tid, T) - base) > 0.05
            net.p["W2"].copy_(w2)
    j = lambda a, b: float((a & b).sum() / max((a | b).sum(), 1))
    names = {n: i for i, n in enumerate(NAMES)}
    pairs = {f"{p}-{q}": j(used[names[p]], used[names[q]]) for p, q in itertools.combinations(NAMES, 2)}
    return dict(arm=arm, H=H, seed=seed, learned=int((acc == 1).sum()), steps=steps, compute=compute, memory=net.n_params(),
                fire=float(sio.firing_share(net, None).mean()), used_per_task=float(used.sum(1).mean()), pair_overlap=pairs)


def per_task_loss(out, y, tid, T):
    l = torch.nn.functional.cross_entropy(out, y, reduction="none")
    return (torch.zeros(T).index_add_(0, tid, l) / torch.bincount(tid, minlength=T).float()).numpy()


def rows():
    return [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []


def prediction():
    return {"all": [
        {"measure": "learned_h12", "arm": "gates", "is": ">=", "value": 6, "stat": "min"},
        {"measure": "learned_h8", "arm": "sep", "is": ">=", "value": 6, "stat": "min"},
        {"measure": "learned_h8", "arm": "gate", "is": "<", "than_arm": "gates"},
        {"measure": "overlap_related", "arm": "gates", "is": ">", "than_arm": "gates_unrelated"},
    ]}


def results():
    out = {"arms": {a: {} for a in ARMS + ["gates_unrelated"]}}
    for r in sorted(rows(), key=lambda r: r["seed"]):
        a = out["arms"][r["arm"]]
        a.setdefault(f"learned_h{r['H']}", []).append(r["learned"]); a.setdefault(f"compute_h{r['H']}", []).append(r["compute"])
        if r["arm"] == "gates" and r["H"] == 16:
            po = r["pair_overlap"]
            a.setdefault("overlap_related", []).append(st.mean([po["add-one_more"], po["add-double"]]))
            out["arms"]["gates_unrelated"].setdefault("overlap_related", []).append(st.mean([po["one_more-max"], po["one_more-min"], po["double-abs_diff"], po["max-abs_diff"]]))
    return out


def table():
    rs = rows()
    print("arm      H   all 6 learned  mean learned  compute(med,1e6)  memory  fire  nodes used/task  overlap add~one_more, add~double | unrelated pairs (max-min, max-abs_diff, min-abs_diff)")
    for H in SIZES:
        ref = [r for r in rs if r["arm"] == "sep" and r["H"] == H and r["learned"] == 6]
        for arm in ARMS:
            q = [r for r in rs if r["arm"] == arm and r["H"] == H]
            if not q: continue
            ok = [r for r in q if r["learned"] == 6]
            po = lambda k: st.mean(r["pair_overlap"][k] for r in q)
            print(f"{arm:<9}{H:<4}{len(ok):>3}/{len(q):<9}{st.mean(r['learned'] for r in q):>8.2f}{st.median(r['compute'] for r in q)/1e6:>14.2f}{q[0]['memory']:>9}"
                  f"{st.mean(r['fire'] for r in q):>7.2f}{st.mean(r['used_per_task'] for r in q):>8.1f}   {po('add-one_more'):.2f}, {po('add-double'):.2f} | {po('max-min'):.2f}, {po('max-abs_diff'):.2f}, {po('min-abs_diff'):.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table", action="store_true"); ap.add_argument("--register", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.register:
        protocol.register(dict(id=EID, agent="shared-io", question="Can one shared 7-node number output channel serve six tasks whose answers are small numbers (add, one more, double, max, min, absolute difference), and do related tasks (add, one more, double) share nodes?",
            hypothesis="A signed gate names the task for a shared number output as it did for a shared yes/no output; the 0-to-1 gate needs more hidden nodes. Tasks that are special cases of add (one more = add 1, double = add a to a) should use overlapping nodes more than unrelated ones.",
            prediction=prediction(), arms={x: x for x in ARMS}, tasks=NAMES, representation="numbers 0..3 as 3-node thermometer +-1 codes (absent = 0); answers 0..6 as one node per value; cross-entropy over 7 nodes",
            seeds=SEEDS, budget=dict(max_steps=1500, sizes=SIZES, optimiser="Adam lr 0.1"), command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e6_numberout.py",
            script="growing_networks/work/shared_io/e6_numberout.py", components=protocol.component_versions([]), source="brief item 6"))
    elif a.table: table()
    elif a.report:
        r = results(); print(json.dumps(protocol.judge(prediction(), r), indent=1, default=str)); protocol.report(EID, r, notes="rows: growing_networks/work/shared_io/e6_runs.jsonl")
    else:
        done = {(r["arm"], r["H"], r["seed"]) for r in rows()}
        for H in SIZES:
            for arm in ARMS:
                for seed in SEEDS:
                    if (arm, H, seed) in done: continue
                    with OUT.open("a") as f: f.write(json.dumps(run(arm, H, seed)) + "\n")
