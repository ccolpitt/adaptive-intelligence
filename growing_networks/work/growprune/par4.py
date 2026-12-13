"""gp08: why does four-input parity not get learned in gp05, and is it the step budget, the cap on hidden neurons, or the wait?

  python par4.py            register, run, report (results/gp08.json)
  python par4.py --dry --tag X --seeds ...
"""
import argparse, json, time
from pathlib import Path
from gp import *
from exp import P_, Q_
from big import T4, run_fixed
import big

HERE = Path(__file__).resolve().parent
EID = "gp08"
SEEDS = list(range(9600, 9606))
TASK = T4["parity4"]
STEPS = 12000
ARMS = {
    "grow_lined_up_wait100_cap6": (P_(window=100, max_hidden=6), None),
    "grow_lined_up_wait100_cap10": (P_(window=100, max_hidden=10), None),
    "grow_lined_up_wait500_cap10": (P_(window=500, max_hidden=10), None),
    "grow_random_0.3_wait500_cap10": (P_(start="random", scale=0.3, window=500, max_hidden=10), None),
    "fixed_4_hidden": ("fixed", 4), "fixed_6_hidden": ("fixed", 6), "fixed_8_hidden": ("fixed", 8),
}
PRED = {"all": [
    {"measure": "learned:parity4", "arm": "grow_lined_up_wait100_cap6", "is": "<", "value": 0.5, "stat": "mean"},
    {"measure": "learned:parity4", "arm": "grow_lined_up_wait500_cap10", "is": ">=", "value": 0.8, "stat": "mean"},
    {"measure": "learned:parity4", "arm": "fixed_8_hidden", "is": ">=", "value": 0.8, "stat": "mean"},
]}


def execute(seeds):
    big.MAXS = STEPS
    res = {"arms": {a: {} for a in ARMS}}
    for arm, spec in ARMS.items():
        if spec[0] == "fixed":
            rows = [run_fixed(TASK, s, spec[1]) for s in seeds]
        else:
            rows = [run(TASK, s, spec[0], None, max_steps=STEPS) for s in seeds]
        for r in rows:
            r["compute"] = r["grow_compute"] + r["prune_compute"]
        for m in rows[0]:
            res["arms"][arm][f"{m}:parity4"] = [r[m] for r in rows]
        r = res["arms"][arm]; st = sorted(x for x in r["steps:parity4"] if x is not None)
        print(f"{arm:<34} learned {sum(r['learned:parity4'])}/{len(seeds)} hidden {np.bincount(r['hidden:parity4']).tolist()} med steps {st[len(st)//2] if st else None} "
              f"[{time.strftime('%H:%M:%S')}]", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true"); ap.add_argument("--tag", default="x"); ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    seeds = a.seeds or SEEDS
    if not a.dry:
        protocol.register(dict(
            id=EID, agent="growprune",
            question="Four-input parity (is an odd number of the four inputs true?) was learned on 0 of 10 runs by the growing policy in gp05 within 2,500 steps and a cap of 6 hidden neurons. Is that because of the step budget, the cap on hidden neurons, or the length of the wait before adding?",
            hypothesis="Parity of four inputs needs at least 2 and typically 4 hidden neurons with tanh and squared error, and the optimisation is slow near the flat start; so with 12,000 steps and a wait of 500 steps before each addition and room for 10 neurons the growing policy should learn it on most runs, and fixed networks of 8 hidden neurons should too, while the original cap of 6 and wait of 100 should still fail on most.",
            prediction=PRED, arms={k: json.dumps(v) for k, v in ARMS.items()}, tasks=["parity4"], representation=REP.key, seeds=seeds,
            budget={"max_steps": STEPS, "rate": 0.5}, command="cd growing_networks/work/growprune && python par4.py", script="growing_networks/work/growprune/par4.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gp05"]))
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
