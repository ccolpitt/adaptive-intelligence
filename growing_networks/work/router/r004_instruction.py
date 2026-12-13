"""r004: the gate computed from a structured instruction. Trained on 18 tasks, 6 held back (2 per skill). Seeds 0..4."""
import sys, json, time
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from rinst import *
from tasks2 import make_tasks2
from swarm import protocol

EID = "r004-gate-from-instruction"
SEEDS = [0, 1, 2, 3, 4]
ARMS = {"inst_64": (64, 0.01), "inst_128": (128, 0.01)}


def baselines(Y, C, tr, ho):
    """majority: the most common answer of trained tasks of the same skill, per question. nearest: copy the trained task whose
    instruction is nearest (fewest differing numbers)."""
    Yn, Cn = Y.numpy(), C.numpy()
    maj, nn = [], []
    for t in ho:
        same = [s for s in tr if Cn[s, :3].argmax() == Cn[t, :3].argmax()]
        m = np.sign(Yn[same].sum(0) + 1e-9)
        maj.append(float((m == Yn[t]).mean()))
        j = same[int(np.argmin([np.abs(Cn[s] - Cn[t]).sum() for s in same]))]
        nn.append(float((Yn[j] == Yn[t]).mean()))
    return float(np.mean(maj)), float(np.mean(nn))


def main():
    dry = "--dry" in sys.argv
    pred = {"all": [
        {"measure": "train_kept", "arm": "inst_64", "is": ">=", "value": 18},
        {"measure": "open_mean_train", "arm": "inst_64", "is": "<=", "value": 16},
        {"measure": "held_acc", "arm": "inst_64", "is": "<", "value": 0.8},
        {"measure": "held_exact", "arm": "inst_64", "is": "<=", "value": 0}]}
    if not dry:
        protocol.register(dict(id=EID, agent="router",
            question="If each task's gate (and its bias and outgoing weights) is computed from a structured instruction by learned linear maps, do trained tasks keep few open gates, and does a task never trained on get a useful gate and answer?",
            hypothesis="With a cost on the soft count of open gates felt only by tasks already right, the instruction gate keeps all 18 trained tasks right with at most 16 of 64 gates open. Held-back tasks get a gate but are not answered: residue thresholds and parity masks are not linear in the instruction, so held-back accuracy stays below 0.8 and no held-back task is fully right.",
            prediction=pred,
            arms={"inst_H": "H hidden; gate logits, bias, outgoing weight and answer bias are linear maps of the 14-number instruction; hard gate with straight-through; cost 0.01 x soft open count on tasks already right, after 1000 steps; at least 3000 steps"},
            tasks=["18 trained, 6 held back (2 per skill, drawn per seed)"], representation="8 input bits +-1; instruction 14 numbers", seeds=SEEDS,
            budget={"max_steps": 6000, "lr": 0.03}, command="taskset -c 2 .venv/bin/python growing_networks/work/router/r004_instruction.py",
            script="growing_networks/work/router/r004_instruction.py", follows=["r002-gates-that-close", "instructions e1-e10"], components=protocol.component_versions([])))
    T = make_tasks2()
    C, Y, sk = T["code"], T["Y"], T["skill"]
    keys = ["train_kept", "open_mean_train", "open_mean_held", "held_acc", "held_exact", "base_majority", "base_nearest", "gate_cost_per_question", "per_question", "train_compute"]
    res = {"arms": {a: {k: [] for k in keys} for a in ARMS}}
    rows = []
    for s in SEEDS:
        rng = np.random.default_rng(500 + s)
        ho = np.concatenate([rng.choice(np.where(sk == k)[0], 2, replace=False) for k in range(3)])
        tr = np.setdiff1d(np.arange(24), ho)
        bm, bn = baselines(Y, C, list(tr), list(ho))
        for a, (H, lam) in ARMS.items():
            net = INet(C.shape[1], H, 77 * s + H)
            o = fit_inst(net, C[tr], Y[tr], lam=lam)
            acc_tr, op_tr = evaluate(net, C[tr], Y[tr])
            acc_ho, op_ho = evaluate(net, C[ho], Y[ho])
            gc = gate_cost_per_task(net, C[tr]).mean().item()
            r = dict(train_kept=int((acc_tr == 1).sum()), open_mean_train=float(op_tr.mean()), open_mean_held=float(op_ho.mean()),
                     held_acc=float(acc_ho.mean()), held_exact=int((acc_ho == 1).sum()), base_majority=bm, base_nearest=bn,
                     gate_cost_per_question=gc / Q, per_question=float((op_tr * PER_NEURON + 1).mean()) + gc / Q, train_compute=o["compute"])
            for k in keys:
                res["arms"][a][k].append(r[k])
            rows.append(dict(seed=s, arm=a, held=[T["names"][i] for i in ho], held_acc_each=acc_ho.tolist(), **r))
            print(s, a, json.dumps({k: round(v, 3) for k, v in r.items()}), flush=True)
            json.dump(rows, open(HERE / "r004_rows.json", "w"))
    j = protocol.judge(pred, res)
    print(j["verdict"], json.dumps(j["parts"]))
    if not dry:
        protocol.report(EID, res, notes="Rows in growing_networks/work/router/r004_rows.json. Gate cost is paid once per task and spread over its 256 questions.")


main()
