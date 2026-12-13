"""gp06: the grow-then-remove policy on tasks with held-back questions (sums and differences, comparisons, calculator),
using the round-eight network and task code in work/squeeze/sq.py unchanged (imported, not edited).

  python sq6.py            register, run, report (results/gp06.json)
  python sq6.py --dry --tag X --seeds ...
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "growing_networks/work/squeeze"))
import torch
import sq
from swarm import protocol

HERE = Path(__file__).resolve().parent
EID = "gp06"
SEEDS = list(range(8700, 8712))
TASKS = ["sumdiff", "compare", "calc"]
CAP = {"sumdiff": 8000, "compare": 4000, "calc": 4000}
WD = 0.01

_orig_grown = sq.grown_net


def make_grown(start):
    def grown(old, t, kind, seed):
        new = _orig_grown(old, t, kind, seed)
        h = old.h
        with torch.no_grad():
            if start == "zero_out":
                new.Wo[h:] = 0.0
            elif start == "small_in":
                new.W[..., h:] *= 0.1
            elif start == "copy":
                j = int(np.random.default_rng(seed).integers(h))
                new.W[..., h] = old.W[..., j] + 0.05 * torch.randn_like(old.W[..., j])
                new.b[h] = old.b[j]
                new.Wo[h] = old.Wo[j] + 0.03 * torch.randn_like(old.Wo[j])
        return new
    return grown


def snapshot(net):
    return ({n: p.detach().clone() for n, p in net.named_parameters()}, {n: m.clone() for n, m in net.mask.items()}, net.alive.clone())


def restore(net, s):
    P, M, A = s
    with torch.no_grad():
        for n, p in net.named_parameters():
            p.copy_(P[n])
    net.mask = {n: m.clone() for n, m in M.items()}; net.alive = A.clone()


def copy_net(net, t, seed):
    new = sq.build(t, net.h, net.kind, seed)
    restore(new, snapshot(net))
    return new


def prune_neurons(net, t, ft=100):
    """Remove a whole neuron (smallest outgoing strengths first) if every training question is still right after at most 100 retraining steps."""
    changed = True
    while changed:
        changed = False
        order = sorted([i for i in range(net.h) if net.alive[i] > 0], key=lambda i: float(net.Wo[i].abs().sum()))
        if len(order) <= 1:
            break
        for i in order:
            snap = snapshot(net)
            with torch.no_grad():
                net.alive[i] = 0.0; net.mask["Wo"][i] = 0.0; net.mask["W"][..., i] = 0.0
            net.apply_masks()
            s, _, _ = sq.train(net, t, ft, lr=0.01)
            if s is not None:
                changed = True
                break
            restore(net, snap)
    return net


ARMS = {
    "original_start_wait200": dict(start="orig", window=200, remove="none"),
    "zero_outgoing_start": dict(start="zero_out", window=200, remove="none"),
    "small_incoming_start": dict(start="small_in", window=200, remove="none"),
    "copy_of_existing_start": dict(start="copy", window=200, remove="none"),
    "original_start_wait1000": dict(start="orig", window=1000, remove="none"),
    "original_then_remove_neurons": dict(start="orig", window=200, remove="neurons"),
    "original_then_remove_connections": dict(start="orig", window=200, remove="conns"),
    "original_then_remove_neurons_and_connections": dict(start="orig", window=200, remove="both"),
}


def run_cell(task, seed, spec, cache):
    t = sq.make_task(task, seed)
    key = (task, seed, spec["start"], spec["window"])
    if key not in cache:
        sq.grown_net = make_grown(spec["start"])
        t0 = time.time()
        net, r = sq.run_grow(t, "add", seed, wd=WD, window=spec["window"], cap=CAP[task] if spec['window'] <= 200 else 24000, maxh=40)
        cache[key] = (net, r, time.time() - t0)
    net0, r0, secs = cache[key]
    r = dict(r0)
    if spec["remove"] != "none" and r0["fit"]:
        net = copy_net(net0, t, seed)
        if spec["remove"] in ("neurons", "both"):
            prune_neurons(net, t)
        if spec["remove"] in ("conns", "both"):
            sq.prune_net(net, t, 100)
        r = sq.result(net, t, r0["steps"], dict(total_steps=r0["total_steps"], before_work=r0["work"], before_held=r0["held"]))
        r["fit"] = int(sq.acc(net, t, t.tr) == 1.0)
    r["commonest"] = t.baselines["commonest"]
    return r


def execute(seeds):
    res = {"arms": {a: {} for a in ARMS}}
    cache = {}
    for task in TASKS:
        for arm, spec in ARMS.items():
            rows = [run_cell(task, s, spec, cache) for s in seeds]
            A = res["arms"][arm]
            A[f"fit:{task}"] = [r["fit"] for r in rows]
            A[f"held:{task}"] = [r["held"] if r["fit"] else -1.0 for r in rows]
            A[f"work:{task}"] = [r["work"] if r["fit"] else None for r in rows]
            A[f"live_neurons:{task}"] = [r["live"] for r in rows]
            A[f"total_steps:{task}"] = [r["total_steps"] if "total_steps" in r else None for r in rows]
            fitted = [r["held"] for r in rows if r["fit"]]
            print(f"{task:<8}{arm:<48} fit {sum(A['fit:'+task])}/{len(seeds)} held(fit) {np.mean(fitted) if fitted else float('nan'):.3f} "
                  f"work median {np.median([r['work'] for r in rows if r['fit']]) if fitted else None} neurons {np.bincount(A['live_neurons:'+task]).tolist()} "
                  f"[{time.strftime('%H:%M:%S')}]", flush=True)
    return res


PRED = {"all": [
    {"measure": "fit:sumdiff", "arm": "original_start_wait200", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "held:sumdiff", "arm": "original_start_wait1000", "is": ">", "than_arm": "original_start_wait200", "times": 1.0, "stat": "mean"},
    {"measure": "work:sumdiff", "arm": "original_then_remove_connections", "is": "<", "than_arm": "original_start_wait200", "times": 1.0},
    {"measure": "held:sumdiff", "arm": "original_then_remove_neurons_and_connections", "is": ">=", "value": 0.2, "stat": "mean"},
    {"measure": "held:compare", "arm": "original_then_remove_neurons_and_connections", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "held:sumdiff", "arm": "zero_outgoing_start", "is": "<=", "value": 0.5, "stat": "mean"},
]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--tag", default="x"); ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    seeds = a.seeds or SEEDS
    if not a.dry:
        protocol.register(dict(
            id=EID, agent="growprune",
            question="On sums and differences, comparisons and the calculator (with a third of the questions held back), how do the way a new neuron is started, the wait before adding, and removing neurons or connections afterwards change the number of neurons, the work per question and the share of held-back questions answered?",
            hypothesis="Finding M2: growing from one neuron with weight decay 0.01 and stopping at the first fit answers about 0.35 to 0.46 of held-back sums and 0.9 of held-back comparisons. A longer wait (1000 steps) raises held-back sums. Removing connections lowers work per question without lowering held-back answers by more than 0.05. How the new neuron is started changes little here because the network is trained by Adam, not plain gradient steps.",
            prediction=PRED, arms={k: json.dumps(v) for k, v in ARMS.items()}, tasks=TASKS, representation="work/squeeze/sq.py layouts (one hot / learned symbol vectors)", seeds=seeds,
            budget={"caps": CAP, "cap_when_wait_1000": 24000, "weight_decay": WD, "retrain_steps_per_removal_trial": 100},
            command="cd growing_networks/work/growprune && python sq6.py", script="growing_networks/work/growprune/sq6.py",
            components=protocol.component_versions(["task ladder", "experiment protocol", "verdict calculator"]),
            follows=["sq006", "sq008", "sq009"]))
    t0 = time.time()
    res = execute(seeds)
    j = protocol.judge(PRED, res); print("verdict:", j["verdict"], "minutes", round((time.time() - t0) / 60, 1))
    out = HERE / "results" / (f"dry_{EID}_{a.tag}.json" if a.dry else f"{EID}.json")
    json.dump(res, open(out, "w"))
    if not a.dry:
        protocol.report(EID, res)
        protocol.post("growprune", "finding", f"{EID}: verdict {j['verdict']}. See growing_networks/records/experiments.jsonl and swarm/agents/growprune/handoff.md.", stream="growing networks", refs=[EID])


if __name__ == "__main__":
    main()
