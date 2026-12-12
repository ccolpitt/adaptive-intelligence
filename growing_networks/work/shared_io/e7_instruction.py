"""s008: the task named by a STRUCTURED instruction instead of a free learned label, tested on
combinations never seen in training (zero-shot: nothing about the held-back task is fitted).

Family (same as s005): 4 base functions of three bits (and3, or3, majority3, if-then-else) each
applied after negating some of the three inputs (8 patterns): 32 tasks, duplicates removed.
Instruction channel, 7 nodes: one-hot of the base function (4 nodes) and the negation pattern
(3 nodes, +1 = negated, -1 = not). Held back per run: 6 combinations. The network is trained on the
other 26 and then asked the held-back combinations with only their instruction code.

Arms (one shared yes/no output node in all):
  iinput  the instruction nodes are 7 extra inputs read by the hidden nodes (an input can only add)
  igates  hidden node multiplier = tanh(E . instruction + theta): the instruction steers
  ihgates as igates but exactly -1/0/+1 in the forward pass (straight-through gradient)
  Control with a free label per task cannot answer a held-back task at all (no label): its accuracy
  is the base rate, reported as 'base_rate' (guess the most common answer in the training tasks' questions).

Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e7_instruction.py [--table | --register | --report]
"""
import argparse, itertools, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio
from swarm import protocol

EID = "s008-structured-instruction"
OUT = HERE / "e7_runs.jsonl"
ARMS = ["iinput", "igates", "ihgates"]
SIZES = [16, 32]
SEEDS = list(range(10))
BASES = ["and3", "or3", "majority3", "mux"]
KI = 7


def code(name):
    base, flips = name.rsplit("_", 1)
    c = [1.0 if base == b else -1.0 for b in BASES] + [1.0 if f == "1" else -1.0 for f in flips]
    return c


class NetI(sio.Net):
    def __init__(self, arm, tasks, seed, hid):
        T = len(tasks)
        super().__init__("sep" if False else "gates", T, seed, hid=hid)   # reuse W1,b1,W2 init
        g = torch.Generator().manual_seed(seed + 5)
        self.arm = arm
        self.C = torch.tensor([code(t.name) for t in tasks], dtype=torch.float32)
        d = self.d_in + (KI if arm == "iinput" else 0)
        self.p = {"W1": torch.randn(d, hid, generator=g) / 3 ** 0.5, "b1": torch.zeros(hid),
                  "W2": torch.randn(hid, 1, generator=g) / hid ** 0.5}
        if arm != "iinput":
            self.p["E"] = torch.randn(hid, KI, generator=g) * 0.3
            self.p["th"] = torch.zeros(hid)
        for v in self.p.values(): v.requires_grad_(True)

    def gates(self, tid):
        if self.arm == "iinput": return None
        t = torch.tanh(self.C[tid] @ self.p["E"].T + self.p["th"])
        if self.arm == "ihgates":
            return ((t.abs() > 0.5).float() * torch.sign(t)).detach() + t - t.detach()
        return t

    def forward(self, X, tid, hard=False):
        if self.arm == "iinput": X = torch.cat([X, self.C[tid]], 1)
        h = torch.tanh(X @ self.p["W1"] + self.p["b1"])
        gm = self.gates(tid)
        if gm is not None:
            if hard: gm = (gm.abs() > 0.5).float() * torch.sign(gm)
            h = h * gm
        return (h @ self.p["W2"])[:, 0], gm

    def fwd_count(self, X, tid, gm):
        nnz = (X != 0).sum(1).float() + (KI if self.arm == "iinput" else 0)
        on = torch.ones(len(tid), self.H) if gm is None else (gm.abs() > 0.5).float()
        per_q = (on * (nnz[:, None] + 1.0)).sum(1)
        if gm is not None: per_q = per_q + on.sum(1)
        return float(per_q.sum())

    def gate_cost(self, tid):
        return 0.0 if self.arm == "iinput" else self.H * KI * len(torch.unique(tid))


def run(arm, H, seed):
    tasks = sio.struct_tasks(); rng = np.random.default_rng(1000 + seed)
    perm = rng.permutation(len(tasks)); ho = [tasks[i] for i in perm[:6]]; tr = [tasks[i] for i in perm[6:]]
    order = tr + ho
    net = NetI(arm, order, seed, H)
    X, Y, tid, w = sio.pack(tr)
    r = sio.train(net, X, Y, tid, w, lr=0.1, max_steps=2000)
    Xh, Yh, tidh, _ = sio.pack(ho)
    tidh = tidh + len(tr)
    with torch.no_grad():
        out, _ = net.forward(Xh, tidh, hard=True)
        pred = (out > 0).float()
        per = [float((pred[tidh == len(tr) + j] == Yh[tidh == len(tr) + j]).float().mean()) for j in range(len(ho))]
        learned_ho = sum(p == 1.0 for p in per)
    # control 1 (no information about the held-back task): for each question, the majority answer of the trained tasks on it
    tab = np.array([t.table for t in tr], dtype=float); maj = (tab.mean(0) > 0.5).astype(float)
    base_acc = float(np.mean([np.mean(maj == np.array(t.table)) for t in ho]))
    # control 2 (a lookup using the instruction): answer with the trained task whose instruction code is nearest
    C = [np.array(code(t.name)) for t in tr]
    nn_acc = float(np.mean([np.mean(np.array(tr[int(np.argmin([np.abs(c - np.array(code(t.name))).sum() for c in C]))].table) == np.array(t.table)) for t in ho]))
    return dict(arm=arm, H=H, seed=seed, train_learned=int((r["acc"][:len(tr)] == 1).sum()), n_train=len(tr), steps=r["steps"],
                compute=r["compute"], memory=net.n_params(), fire=float(((net.gates(torch.arange(len(order))) if net.gates(torch.arange(1)) is not None else torch.ones(1, 1)).abs() > 0.5).float().mean()),
                heldout_acc=float(np.mean(per)), heldout_learned=int(learned_ho), base_rate_acc=base_acc, nn_acc=nn_acc)


def rows():
    return [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []


def prediction():
    return {"all": [
        {"measure": "heldout_acc_h32", "arm": "igates", "is": ">", "than_arm": "base_rate"},
        {"measure": "heldout_acc_h32", "arm": "igates", "is": ">", "than_arm": "iinput"},
        {"measure": "heldout_acc_h32", "arm": "igates", "is": ">", "than_arm": "nearest_instruction"},
        {"measure": "train_learned_h32", "arm": "igates", "is": ">=", "value": 26, "stat": "min"},
    ]}


def results():
    out = {"arms": {a: {} for a in ARMS + ["base_rate", "nearest_instruction"]}}
    for r in sorted(rows(), key=lambda r: r["seed"]):
        a = out["arms"][r["arm"]]
        a.setdefault(f"heldout_acc_h{r['H']}", []).append(r["heldout_acc"]); a.setdefault(f"train_learned_h{r['H']}", []).append(r["train_learned"])
        a.setdefault(f"heldout_learned_h{r['H']}", []).append(r["heldout_learned"]); a.setdefault(f"compute_h{r['H']}", []).append(r["compute"])
        if r["arm"] == "iinput":
            out["arms"]["base_rate"].setdefault(f"heldout_acc_h{r['H']}", []).append(r["base_rate_acc"])
            out["arms"]["nearest_instruction"].setdefault(f"heldout_acc_h{r['H']}", []).append(r["nn_acc"])
    return out


def table():
    rs = rows()
    print("arm      H   trained tasks learned (of 26, mean)  held-back accuracy, zero-shot (mean)   held-back tasks exactly right (of 6, mean)  base rate  nearest-instruction  fire  compute(med,1e6)  memory")
    for H in SIZES:
        for arm in ARMS:
            q = [r for r in rs if r["arm"] == arm and r["H"] == H]
            if q: print(f"{arm:<9}{H:<4}{st.mean(r['train_learned'] for r in q):>8.1f}{st.mean(r['heldout_acc'] for r in q):>30.3f}{st.mean(r['heldout_learned'] for r in q):>34.2f}"
                        f"{st.mean(r['base_rate_acc'] for r in q):>10.3f}{st.mean(r['nn_acc'] for r in q):>8.3f}{st.mean(r['fire'] for r in q):>7.2f}{st.median(r['compute'] for r in q)/1e6:>10.2f}{q[0]['memory']:>8}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--table", action="store_true"); ap.add_argument("--register", action="store_true"); ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.register:
        protocol.register(dict(id=EID, agent="shared-io", question="If the task is named by a structured instruction (base function and negation pattern as separate coordinates), does a steered network answer combinations it was never trained on, zero-shot?",
            hypothesis="An instruction that multiplies hidden nodes can pick, for a new combination of known parts, the hidden nodes that carry those parts; an instruction that only adds to the hidden nodes cannot negate an input, so it should do worse. Free labels cannot answer a held-back task at all.",
            prediction=prediction(), arms={"iinput": "7 instruction nodes as extra inputs", "igates": "multiplier = tanh(E . instruction + theta)", "ihgates": "as igates, exactly -1/0/+1 in the forward pass",
            "base_rate": "for each question, the majority answer of the trained tasks", "nearest_instruction": "copy the trained task whose instruction is nearest"}, tasks=[t.name for t in sio.struct_tasks()], representation="logic bits +-1; instruction nodes +-1; one logit; cross-entropy",
            seeds=SEEDS, budget=dict(max_steps=2000, sizes=SIZES, optimiser="Adam lr 0.1"), command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e7_instruction.py",
            script="growing_networks/work/shared_io/e7_instruction.py", components=protocol.component_versions([]), source="wiki/Channels and shared outputs.md 'Naming the task' stage 'Later'"))
    elif a.table: table()
    elif a.report:
        r = results(); print(json.dumps(protocol.judge(prediction(), r), indent=1, default=str)); protocol.report(EID, r, notes="rows: growing_networks/work/shared_io/e7_runs.jsonl")
    else:
        done = {(r["arm"], r["H"], r["seed"]) for r in rows()}
        for H in SIZES:
            for arm in ARMS:
                for seed in SEEDS:
                    if (arm, H, seed) in done: continue
                    with OUT.open("a") as f: f.write(json.dumps(run(arm, H, seed)) + "\n")
