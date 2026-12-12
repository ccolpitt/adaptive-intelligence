"""s011: few-shot refinement of a structured instruction. Network and family as in s008/s009
(26 trained combinations, 6 held back per run, 32 hidden nodes, one shared yes/no output).
For each held-back combination, k of its 8 questions are given (k = 2, 3, 4; 4 random choices of
which questions). Arms (the rest of the network stays fixed):
  zero      no fit: the instruction code as is
  offset7   change only a 7-number offset added to the instruction code (ridge 0.1 toward 0)
  offset32  change a 32-number offset added to every hidden node's gate pre-activation (ridge 0.1 toward 0)
  scratch   fresh one-task network (32 hidden nodes) trained on the same k questions
Measure: accuracy on the 8-k questions not shown, and whether all 8 are right.
Run: taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e10_fewshot.py [--table|--register|--report]
"""
import argparse, json, sys, statistics as st
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import sio, e7_instruction as e7
from swarm import protocol

EID = "s011-fewshot-instruction"; OUT = HERE / "e10_runs.jsonl"; H = 32; SEEDS = list(range(10)); KS = [2, 3, 4]
NET_ARMS = ["igates", "ihgates"]; LAM = 0.1


def fwd(net, X, slot, delta, mode, hard=False):
    """One task's forward pass with an offset (delta) on the instruction code or on the gate pre-activations."""
    code = net.C[slot] + (delta if mode == "offset7" else 0.0)
    pre = net.p["E"] @ code + net.p["th"] + (delta if mode == "offset32" else 0.0)
    t = torch.tanh(pre)
    if net.arm == "ihgates":
        hardv = (t.abs() > 0.5).float() * torch.sign(t)
        t = hardv if hard else hardv.detach() + t - t.detach()
    h = torch.tanh(X @ net.p["W1"] + net.p["b1"]) * t
    return (h @ net.p["W2"])[:, 0]


def fit_predict(net, slot, xh, yh, fitq, mode):
    delta = torch.zeros(e7.KI if mode == "offset7" else H, requires_grad=True)
    if mode != "zero":
        opt = torch.optim.Adam([delta], lr=0.05); w = torch.full((len(fitq),), 1.0 / len(fitq))
        for _ in range(150):
            out = fwd(net, xh[fitq], slot, delta, mode)
            loss = sio.bce(out, yh[fitq], w) + LAM * (delta ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        return (fwd(net, xh, slot, delta, mode, hard=True) > 0).float()


def run(arm, seed):
    tasks = sio.struct_tasks(); rng = np.random.default_rng(1000 + seed)
    perm = rng.permutation(len(tasks)); ho = [tasks[i] for i in perm[:6]]; tr = [tasks[i] for i in perm[6:]]
    net = e7.NetI(arm, tr + ho, seed, H)
    X, Y, tid, w = sio.pack(tr); sio.train(net, X, Y, tid, w, lr=0.1, max_steps=2000)
    for v in net.p.values(): v.requires_grad_(False)
    rows = []; r2 = np.random.default_rng(seed)
    for j, t in enumerate(ho):
        slot = len(tr) + j; xh, yh = [torch.tensor(a) for a in sio.questions(t)]
        for k in KS:
            for rep in range(4):
                idx = r2.permutation(8); fitq, rest = idx[:k], idx[k:]
                for mode in ("zero", "offset7", "offset32", "scratch"):
                    if mode == "scratch":
                        n2 = sio.Net("sep", 1, seed * 10 + rep, hid=H)
                        sio.train(n2, xh[fitq], yh[fitq], torch.zeros(k, dtype=torch.long), torch.full((k,), 1.0 / k), lr=0.1, max_steps=400)
                        with torch.no_grad(): o, _ = n2.forward(xh, torch.zeros(8, dtype=torch.long))
                        pred = (o > 0).float()
                    else:
                        pred = fit_predict(net, slot, xh, yh, fitq, mode)
                    rows.append(dict(arm=arm, seed=seed, k=k, mode=mode, task=t.name,
                                     acc_rest=float((pred[rest] == yh[rest]).float().mean()), all_right=float((pred == yh).all())))
    return rows


def rows_(): return [json.loads(l) for l in OUT.read_text().splitlines()] if OUT.exists() else []


def prediction():
    return {"all": [
        {"measure": "acc_rest_k3", "arm": "ihgates:offset7", "is": ">", "than_arm": "ihgates:zero"},
        {"measure": "acc_rest_k3", "arm": "ihgates:offset7", "is": ">", "than_arm": "scratch"},
        {"measure": "all_right_k4", "arm": "ihgates:offset7", "is": ">", "than_arm": "ihgates:zero"},
    ]}


def results():
    rs = rows_(); out = {"arms": {}}
    for r in rs:
        key = "scratch" if r["mode"] == "scratch" else r["arm"] + ":" + r["mode"]
        out["arms"].setdefault(key, {})
    for key in out["arms"]:
        for k in KS:
            accs, rights = [], []
            for s in SEEDS:
                q = [r for r in rs if r["seed"] == s and r["k"] == k and ((r["mode"] == "scratch" and r["arm"] == "ihgates") if key == "scratch" else (r["arm"] + ":" + r["mode"] == key))]
                if q: accs.append(st.mean(r["acc_rest"] for r in q)); rights.append(st.mean(r["all_right"] for r in q))
            if accs: out["arms"][key][f"acc_rest_k{k}"] = accs; out["arms"][key][f"all_right_k{k}"] = rights
    return out


def table():
    rs = rows_(); print("arm      method    k questions shown   accuracy on the questions not shown   share of held-back tasks with all 8 right")
    for arm in NET_ARMS:
        for mode in ("zero", "offset7", "offset32", "scratch"):
            if mode == "scratch" and arm != "ihgates": continue
            for k in KS:
                q = [r for r in rs if r["arm"] == arm and r["mode"] == mode and r["k"] == k]
                if q: print(f"{arm:<9}{mode:<10}{k:<20}{st.mean(r['acc_rest'] for r in q):>8.3f}{st.mean(r['all_right'] for r in q):>30.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); [ap.add_argument(f"--{k}", action="store_true") for k in ("table", "register", "report")]; a = ap.parse_args()
    if a.register:
        protocol.register(dict(id=EID, agent="shared-io", question="Starting from a structured instruction, can a held-back combination be made fully right from 2 to 4 of its questions by changing a small offset, better than zero-shot and better than learning it from nothing on those questions?",
            hypothesis="The instruction already puts the network close to the right gates; a seven-number offset on the instruction code, found from a few questions with a pull toward zero, corrects the remaining error without the many-descriptions problem of s005.",
            prediction=prediction(), arms={"zero": "no fit", "offset7": "offset on the instruction code", "offset32": "offset on every hidden node's gate pre-activation", "scratch": "fresh network, k questions"},
            tasks=[t.name for t in sio.struct_tasks()], representation="logic bits +-1; instruction nodes +-1; one logit", seeds=SEEDS, budget=dict(fit_steps=150, H=H, ridge=LAM, k=KS),
            command="taskset -c 11 .venv/bin/python growing_networks/work/shared_io/e10_fewshot.py", script="growing_networks/work/shared_io/e10_fewshot.py", components=protocol.component_versions([]), source="s008, s009, idea i134"))
    elif a.table: table()
    elif a.report:
        r = results(); print(json.dumps(protocol.judge(prediction(), r), indent=1, default=str)); protocol.report(EID, r, notes="rows: growing_networks/work/shared_io/e10_runs.jsonl")
    else:
        done = {(r["arm"], r["seed"]) for r in rows_()}
        for arm in NET_ARMS:
            for s in SEEDS:
                if (arm, s) in done: continue
                rr = run(arm, s)
                with OUT.open("a") as f:
                    for x in rr: f.write(json.dumps(x) + "\n")
                print(arm, s, flush=True)
