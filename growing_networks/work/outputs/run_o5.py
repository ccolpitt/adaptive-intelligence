"""20261216 outputs: experiment o5, is the failure on n_sub slow or stuck?

    OMP_NUM_THREADS=1 taskset -c 8 .venv/bin/python -W ignore growing_networks/work/outputs/run_o5.py
    ... --dry --seeds 12790,12791   (registers nothing; writes results/o5_dry_*.json; about 3 minutes)

In o1, two of six chosen-channel networks (seeds 12701 and 12702) had not learned n_sub ("a - b", answers can be negative so
only the number form is acceptable) after 600 rounds, and answered part of its questions on fingers, which the evaluator
does not accept for it. This runs the same chosen-channel network, on six fresh seeds, for 1500 rounds, and records when
n_sub is learned and what share of its questions are answered on the unacceptable fingers at rounds 600 and 1500.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
import chan
from swarm import protocol

SEEDS = [12720, 12721, 12722, 12723, 12724, 12725]
ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true"); ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
a = ap.parse_args(); seeds = [int(s) for s in a.seeds.split(",")]
out = HERE / "results" / ("o5_dry_" + "_".join(map(str, seeds)) if a.dry else "o5_main")
if not a.dry and out.with_suffix(".json").exists():
    sys.exit("o5_main.json exists")
P = {"all": [
    {"measure": "nsub_learned_by_1500", "arm": "chosen", "is": ">=", "value": 1, "stat": "min"},
    {"measure": "nsub_rounds", "arm": "chosen", "is": ">", "value": 600, "stat": "max"},
]}
if not a.dry:
    protocol.register(dict(
        id="o5-nsub-slow-or-stuck", agent="outputs",
        question="When a chosen-channel network has not learned n_sub (number form only) by round 600 because it answers on fingers, is it slow or stuck?",
        hypothesis="The reward of 0 for every unacceptable answer slowly moves the answering-here neurons off fingers for n_sub, so every network learns n_sub by round 1500; and at least one network on these fresh seeds needs more than 600 rounds, as two of six did in o1.",
        prediction=P, arms={"chosen": "as o1, 1500 rounds"}, tasks=chan.TRAIN, representation="as o1", seeds=seeds,
        budget={"rounds": 1500}, command="OMP_NUM_THREADS=1 taskset -c 8 .venv/bin/python -W ignore growing_networks/work/outputs/run_o5.py",
        script="growing_networks/work/outputs/run_o5.py", components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
        source="follows o1"))
res = {"arms": {"chosen": {"nsub_learned_by_1500": [], "nsub_rounds": [], "nsub_fingers_share_final": [], "all_learned_1500": []}}}
raw = {}
for s in seeds:
    r = chan.train_run(s, "chosen", rounds=1500)
    lr = r["learned_round"]["n_sub"]
    ch = r["final"]["n_sub"]["train"]["channels"]
    R = res["arms"]["chosen"]
    R["nsub_learned_by_1500"].append(int(lr is not None)); R["nsub_rounds"].append(lr)
    R["nsub_fingers_share_final"].append(ch[1] / sum(ch)); R["all_learned_1500"].append(sum(v is not None for v in r["learned_round"].values()))
    r.pop("net"); raw[str(s)] = r
    print(s, "n_sub learned", lr, "all", R["all_learned_1500"][-1], flush=True)
out.with_suffix(".json").write_text(json.dumps({"summary": res, "raw": raw}, default=str, indent=1))
j = protocol.judge(P, res); print(j["verdict"], j["parts"])
if not a.dry:
    protocol.report("o5-nsub-slow-or-stuck", res, notes="detail in growing_networks/work/outputs/results/o5_main.json")
