"""20261216 outputs: experiment o4, ten never-taught tasks.

    CHAN_EXT=1 OMP_NUM_THREADS=1 taskset -c 8 .venv/bin/python -W ignore growing_networks/work/outputs/run_o4.py
    CHAN_EXT=1 ... run_o4.py --dry --seeds 12790,12791,12792     (registers nothing, writes only results/o4_dry_*.json; about 90 s for 3 seeds)

The network is the same "chosen" network as in run_main.py (same 11 taught tasks, same 600 rounds), but ten tasks are held
out, not three. After teaching, each held-out task is put to the network twice: with its written instruction, and with the
instruction words removed (all zeros). The first shows whether the network picks an acceptable output form from the
words; the second is the control that shows what the question numbers alone give.
"""
from __future__ import annotations

import argparse, json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch

assert os.environ.get("CHAN_EXT") == "1", "run with CHAN_EXT=1"
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT))
import chan  # noqa: E402
from swarm import protocol  # noqa: E402

SEEDS = [12710, 12711, 12712, 12713, 12714, 12715]
KINDS = ["number", "yesno", "action"]


def probe(net, task, zero_instruction):
    qs = chan.TASKS[task]["questions"]
    items = [(task, q, v) for q, v in qs]
    x = chan.make_batch(items)
    if zero_instruction:
        x[:, chan.NSLOT:] = 0
    with torch.no_grad():
        vals, ch = chan.read_all(net(x))
    acc_ch = sum(chan.CH[c] in chan.TASKS[task]["accept"] for c in ch) / len(ch)
    right = np.mean([chan.EVALUATOR.mark(task, chan.CH[c], vals[chan.CH[c]][i], items[i][2]) for i, c in enumerate(ch)])
    return acc_ch, float(right), np.bincount(ch, minlength=4).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    out = HERE / "results" / ("o4_dry_" + "_".join(map(str, seeds)) if a.dry else "o4_main")
    if not a.dry and out.with_suffix(".json").exists():
        sys.exit("o4_main.json exists; results are written once")
    P = {"all": [
        {"measure": "acceptable_share_number_tasks", "arm": "with_words", "is": ">=", "value": 0.9},
        {"measure": "acceptable_share_yesno_tasks", "arm": "with_words", "is": ">=", "value": 0.9},
        {"measure": "acceptable_share_action_tasks", "arm": "with_words", "is": ">=", "value": 0.9},
        {"measure": "acceptable_share_all", "arm": "with_words", "is": ">", "than_arm": "without_words", "times": 1.0},
        {"measure": "value_accuracy_all", "arm": "with_words", "is": "<=", "value": 0.5},
    ]}
    if not a.dry:
        protocol.register(dict(
            id="o4-ten-untaught-tasks", agent="outputs",
            question="Across ten never-taught tasks (four number, five yes-or-no, one action), does the network choose an acceptable output form from the written instruction, and does it need the words to do so?",
            hypothesis="o3 used three untaught tasks that shared many words with taught ones. The instruction words carry the kind of answer, so with ten untaught tasks the choice will still be acceptable at least 9 times in 10 for every kind; with the words removed it will be worse; and the values will mostly be wrong because the rules were never taught.",
            prediction=P,
            arms={"with_words": "the chosen-channel network, held-out task given with its instruction",
                  "without_words": "the same trained networks, held-out task given with the instruction words all set to zero (control)"},
            tasks=chan.TRAIN + ["(held out) " + h for h in chan.HELD_OUT],
            representation="as o1", seeds=seeds,
            budget={"rounds": 600, "steps_per_round": 4, "learning_rate": 0.003},
            command="CHAN_EXT=1 OMP_NUM_THREADS=1 taskset -c 8 .venv/bin/python -W ignore growing_networks/work/outputs/run_o4.py",
            script="growing_networks/work/outputs/run_o4.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
            source="follows o3-untaught-tasks. No tuning on these seeds or tasks."))
    res = {"arms": {"with_words": {}, "without_words": {}}}
    raw = {}
    t0 = time.time()
    for s in seeds:
        r = chan.train_run(s, "chosen", rounds=600)
        net = r["net"]
        for arm, zero in (("with_words", False), ("without_words", True)):
            per = {t: probe(net, t, zero) for t in chan.HELD_OUT}
            raw[f"{arm}:{s}"] = per
            R = res["arms"][arm]
            for kind in KINDS:
                ts = [t for t in chan.HELD_OUT if chan.TASKS[t]["kind"] == kind]
                R.setdefault(f"acceptable_share_{kind}_tasks", []).append(float(np.mean([per[t][0] for t in ts])))
            R.setdefault("acceptable_share_all", []).append(float(np.mean([per[t][0] for t in chan.HELD_OUT])))
            R.setdefault("value_accuracy_all", []).append(float(np.mean([per[t][1] for t in chan.HELD_OUT])))
        print(f"seed {s} done {time.time() - t0:.0f}s", flush=True)
    out.with_suffix(".json").write_text(json.dumps({"summary": res, "raw": raw}, indent=1))
    j = protocol.judge(P, res)
    print("verdict", j["verdict"]); [print(p) for p in j["parts"]]
    if not a.dry:
        protocol.report("o4-ten-untaught-tasks", res, notes="Per-task detail in growing_networks/work/outputs/results/o4_main.json")


if __name__ == "__main__":
    main()
