"""gp11: does the choice of error (finding C1: cross-entropy, whose pull does not fade when the output is confidently wrong)
let the growing policy learn four-input parity, which gp05 and gp08 could not with squared error?

  python par4_ce.py            register, run, report (results/gp11.json)
  python par4_ce.py --dry --tag X --seeds ...
"""
import argparse, json, time
from pathlib import Path
from gp import *
from exp import P_
from big import T4

HERE = Path(__file__).resolve().parent
EID = "gp11"
SEEDS = list(range(9610, 9616))
TASK = T4["parity4"]
STEPS = 6000


def run_fixed_loss(task, seed, h, loss):
    rng = np.random.default_rng(seed)
    net = fresh(task.n_inputs, 1, rng)
    x, y = REP.inputs(task), REP.targets(task)
    for _ in range(h):
        add_neuron(net, x, y, rng, dict(start="random", scale=0.3, ncand=1), task)
    net, st = grow(task, rng, dict(ORIG, max_hidden=h, loss=loss), max_steps=STEPS, net=net)
    m, a = net.compute()
    return dict(steps=st, hidden=net.n_hidden, conn=net.n_connections, compute=m + a, learned=int(st is not None))


def run_grow_loss(task, seed, P):
    r = run(task, seed, P, None, max_steps=STEPS)
    r["compute"] = r["grow_compute"]
    return {k: r[k] for k in ("steps", "hidden", "conn", "compute", "learned")}


ARMS = {
    "grow_lined_up_wait100_cap10_squared_error": ("grow", P_(window=100, max_hidden=10, loss="squared")),
    "grow_lined_up_wait100_cap10_cross_entropy": ("grow", P_(window=100, max_hidden=10, loss="cross_entropy")),
    "grow_random_0.3_wait100_cap10_cross_entropy": ("grow", P_(start="random", scale=0.3, window=100, max_hidden=10, loss="cross_entropy")),
    "fixed_4_hidden_cross_entropy": ("fixed", (4, "cross_entropy")),
    "fixed_8_hidden_cross_entropy": ("fixed", (8, "cross_entropy")),
}
PRED = {"all": [
    {"measure": "learned:parity4", "arm": "grow_lined_up_wait100_cap10_squared_error", "is": "<", "value": 0.5, "stat": "mean"},
    {"measure": "learned:parity4", "arm": "grow_lined_up_wait100_cap10_cross_entropy", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "learned:parity4", "arm": "fixed_8_hidden_cross_entropy", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "hidden:parity4", "arm": "grow_lined_up_wait100_cap10_cross_entropy", "is": "<=", "value": 6.0, "stat": "median"},
]}


def execute(seeds):
    res = {"arms": {a: {} for a in ARMS}}
    for arm, (kind, spec) in ARMS.items():
        rows = [run_fixed_loss(TASK, s, *spec) if kind == "fixed" else run_grow_loss(TASK, s, spec) for s in seeds]
        for m in rows[0]:
            res["arms"][arm][f"{m}:parity4"] = [r[m] for r in rows]
        r = res["arms"][arm]; st = sorted(v for v in r["steps:parity4"] if v is not None)
        print(f"{arm:<46} learned {sum(r['learned:parity4'])}/{len(seeds)} hidden {np.bincount(r['hidden:parity4']).tolist()} med steps {st[len(st)//2] if st else None} [{time.strftime('%H:%M:%S')}]", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--tag", default="x"); ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    seeds = a.seeds or SEEDS
    if not a.dry:
        protocol.register(dict(
            id=EID, agent="growprune",
            question="Does training with cross-entropy (finding C1) instead of squared error let the growing policy learn four-input parity, which it did not learn on any of 6 to 10 runs in gp05 and gp08?",
            hypothesis="Squared error on tanh outputs has a nearly flat surface when an output is confidently wrong, which is where the many-neuron start of parity4 sits; cross-entropy keeps its pull (finding C1), so the same growth rule with the same budget should learn parity4 on most runs and fixed networks of 8 hidden neurons should too.",
            prediction=PRED, arms={k: json.dumps([v[0], v[1]]) for k, v in ARMS.items()}, tasks=["parity4"], representation=REP.key, seeds=seeds,
            budget={"max_steps": STEPS, "rate": 0.5}, command="cd growing_networks/work/growprune && python par4_ce.py", script="growing_networks/work/growprune/par4_ce.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gp05", "gp08", "gr020"]))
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
