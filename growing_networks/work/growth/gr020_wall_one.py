"""gr020: wall one (one question wrong, output flat) at the smallest known size, without adding nodes.
Fixed networks: 1 hidden node for each of 12 random three-input functions (the same 12 as gr019), 2 hidden nodes for
four-input parity (smallest known with on/off nodes: out = sum - 2[sum>=2] - 2[sum>=4] type construction). No growth: the size
is fixed at the smallest known. Two representations: signed (tanh output, +-1) and zero_one (sigmoid output, 0/1).
Work = connection uses: steps x questions x connections (every training pass; the mastery check reads the same pass)."""
import argparse, json, time
import numpy as np
from r3lib import *
from share import ROOT, protocol
from growing_networks.core import representations

EXP = "gr020-wall-one-fixed-size"
SEEDS = list(range(2000, 2010))
YARD = json.load(open(ROOT / "growing_networks/work/tasks/smallest_networks_summary.json"))["n"]["3"]
ONE_NODE = sorted(int(k) for k, v in YARD.items() if v["hidden"] == 1)
FUNCS = [int(x) for x in np.random.default_rng(19).choice(ONE_NODE, 12, replace=False)]
P4 = boolean_task("parity4", 4, lambda a, b, c, d: (a + b + c + d) % 2 == 1, "odd number of trues, four inputs")
REPS = {"signed": representations.SIGNED, "zero_one": representations.ZERO_ONE}
ARMS = {  # arm: (rep, error, step rule, rate, restart_every)
    "control_core_error": ("signed", "sq", "sgd", 0.5, 0),
    "ce": ("signed", "ce", "sgd", 0.5, 0),
    "ce_restart": ("signed", "ce", "sgd", 0.5, 400),
    "per_connection_step": ("signed", "sq", "rms", 0.02, 0),
    "zero_one_control": ("zero_one", "sq", "sgd", 0.5, 0),
    "zero_one_ce": ("zero_one", "ce", "sgd", 0.5, 0),
    "zero_one_ce_restart": ("zero_one", "ce", "sgd", 0.5, 400),
}
MAXS = 6000


def run(arm, task, hid, seed):
    repn, mode, rule, rate, rs = ARMS[arm]
    rep = REPS[repn]
    rng = np.random.default_rng(seed)
    net = Network(task.n_inputs, 1, output_squash=rep.output_squash)
    connect_inputs_to_outputs(net, rng)
    for _ in range(hid):
        add_connected_node(net, rng, scale=0.3)
    x, y = rep.inputs(task), rep.targets(task)
    led = [0]
    st = fixed_train(net, x, y, mode, rule, rate, max_steps=MAXS, thr=(0.5 if repn == "zero_one" else 0.0),
                     restart_every=rs, rng=rng, led=led)
    return st, led[0], net.n_connections


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    pred = {"all": [
        {"measure": "mastered12", "arm": "control_core_error", "is": "<", "value": 0.7, "stat": "mean"},
        {"measure": "mastered12", "arm": "ce", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "mastered12", "arm": "per_connection_step", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "mastered12", "arm": "zero_one_ce", "is": ">=", "value": 0.95, "stat": "mean"},
        {"measure": "mastered_p4", "arm": "control_core_error", "is": "<", "value": 0.2, "stat": "mean"},
        {"measure": "mastered_p4", "arm": "ce_restart", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "mastered_p4", "arm": "zero_one_ce_restart", "is": ">=", "value": 0.9, "stat": "mean"},
    ]}
    if not a.dry:
        protocol.register(dict(
            id=EXP, agent="growth",
            question="Wall one: does a training error whose pull does not fade (or a per-connection step size, or restarting one stuck node) master the 12 random one-node three-input functions and four-input parity at their smallest known size, with no growth?",
            hypothesis="The wall is the fading pull of squared error through a saturated output. Leaving the output's own slope out of the error masters at least 95% of the 12 functions at exactly 1 hidden node (control under 70%); four-input parity at 2 hidden nodes needs a restart of one stuck node besides (control under 20%, with restart at least 90%). Holds under both signed and zero_one representations.",
            prediction=pred,
            arms={k: f"rep={v[0]}, error={v[1]}, step rule={v[2]}, rate={v[3]}, restart one random hidden node every {v[4]} steps (0=never)" for k, v in ARMS.items()},
            tasks=[f"function_{n}" for n in FUNCS] + ["parity4"], representation="signed@0.1 and zero_one@0.1 (per arm)", seeds=SEEDS,
            budget={"steps": MAXS, "hidden": "1 for the 12 functions, 2 for parity4 (fixed, no growth)", "functions": FUNCS},
            command="cd growing_networks/work/growth && python gr020_wall_one.py", script="growing_networks/work/growth/gr020_wall_one.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["gr019-saturation-random-functions"]))
    res = {"arms": {k: {"mastered12": [], "steps12": [], "work12": [], "mastered_p4": [], "steps_p4": [], "work_p4": []} for k in ARMS}}
    per = {}
    for arm in ARMS:
        t0 = time.time(); r = res["arms"][arm]
        for num in FUNCS:
            rr = [run(arm, tasks.boolean_function(3, num), 1, s) for s in SEEDS]
            per[f"{arm}|{num}"] = float(np.mean([v[0] is not None for v in rr]))
            for st, w, c in rr:
                r["mastered12"].append(int(st is not None)); r["steps12"].append(st); r["work12"].append(w if st is not None else None)
        rr = [run(arm, P4, 2, s) for s in SEEDS]
        for st, w, c in rr:
            r["mastered_p4"].append(int(st is not None)); r["steps_p4"].append(st); r["work_p4"].append(w if st is not None else None)
        m12 = np.mean(r["mastered12"]); pf = [per[f"{arm}|{n}"] for n in FUNCS]
        ok12 = [v for v in r['steps12'] if v is not None]; okp = [v for v in r['steps_p4'] if v is not None]
        print(f"{arm:22s} 12 funcs mastered {m12:.3f} (worst function {min(pf):.1f}, {sum(p >= 0.9 for p in pf)}/12 functions at >=9/10 seeds) "
              f"median steps {np.median(ok12) if ok12 else None} median work {np.median([v for v in r['work12'] if v is not None]) if ok12 else None} | parity4 {sum(r['mastered_p4'])}/10 "
              f"median steps {np.median(okp) if okp else None} | {time.time()-t0:.0f}s", flush=True)
    j = protocol.judge(pred, res); print("verdict:", j["verdict"], [p["verdict"] for p in j["parts"]])
    if not a.dry:
        protocol.report(EXP, res); json.dump(dict(res=res, per=per, funcs=FUNCS), open("gr020_results.json", "w"))


if __name__ == "__main__":
    main()
