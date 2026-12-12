"""l017: the per-connection step rule that mastered the bracket tasks (tasks' t007 `adam_wide`), written as DATA in the
strategy language (memory per connection and per bias, one local rule applied at every connection and every bias),
reproduces tasks' result: same network start, same step count to mastery, mastered by the protected scorer.

Task: e_brackets (486 questions), representation one_hot (identity outputs), 128 hidden nodes in one layer, normal(0, 0.5)
start taken from tasks' fastnet.Net with seeds 10..14 (so the START is the same as t007's), step 0.01, mastery tested every 50
steps (as t007 does; the test is paid for in work).
    taskset -c 13 .venv/bin/python growing_networks/work/language/l017_bracket_step_rule_as_data.py register
    taskset -c 13 .venv/bin/python growing_networks/work/language/l017_bracket_step_rule_as_data.py run      # resumable
    taskset -c 13 .venv/bin/python growing_networks/work/language/l017_bracket_step_rule_as_data.py report record
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "tasks"))
import fastnet, ladder_v1 as L
from t005_ladder_difficulty import Rep
from growing_networks.core import evaluator
from growing_networks.work.language import gnlang
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l017-step-rule-as-data-on-brackets"
SEEDS = [10, 11, 12, 13, 14]
T007 = {10: 13550, 11: 9550, 12: 5850, 13: 7300, 14: 7600}          # tasks' t007 adam_wide, steps to mastery
OUT = HERE / "l017_runs.jsonl"
PRED = {"all": [
    {"measure": "mastered", "arm": "as_data", "is": ">=", "value": 1.0, "stat": "mean"},
    {"measure": "core_checked", "arm": "as_data", "is": ">=", "value": 1.0, "stat": "mean"},
    {"measure": "steps_gap", "arm": "as_data", "is": "<=", "value": 100, "stat": "max"}]}


def strategy():
    s = gnlang.load(HERE / "strategies" / "local-per-connection-step-from-running-averages.json")
    s["setup"] = []
    s["rules"] = [s["rules"][0], {"when": {"all": [{"every": 50}, {"mastered": "current"}]}, "do": [{"stop": "mastered"}]}]
    s["name"] = "bracket-step-rule-as-data"
    return s


def one(seed):
    task = L.BRACKETS
    rep = Rep(task, "one_hot")
    fnet = fastnet.Net(rep.width, [128], task.n_outputs, np.random.default_rng(seed), 0.5)
    run = gnlang.Run(strategy(), [task], rep, 0, {"steps": 20000, "trace": False})
    run.net = fnet.to_core()
    run.born_node = {i: 0 for i in run.net.node_id}
    t0 = time.time()
    res = run.go()
    ok = bool(evaluator.score(run.net, task, rep)["mastered"])
    return dict(seed=seed, steps=res["steps_to_mastery"], mastered=int(res["mastered"]), core_checked=int(ok), work=res["work"],
                passes=res["passes"], connections=res["connections"], hidden=res["hidden"], t007_steps=T007[seed],
                seconds=round(time.time() - t0), memory_numbers=2 * res["connections"] + 2 * (res["nodes"] - 17),
                representation="one_hot")


def run_all():
    done = {json.loads(l)["seed"] for l in OUT.read_text().splitlines()} if OUT.exists() else set()
    for s in SEEDS:
        if s in done:
            continue
        r = one(s)
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
        print(r, flush=True)


def results():
    rows = [json.loads(l) for l in OUT.read_text().splitlines()]
    return {"arms": {"as_data": dict(mastered=[r["mastered"] for r in rows], core_checked=[r["core_checked"] for r in rows],
                                     steps_gap=[abs((r["steps"] or 10 ** 6) - r["t007_steps"]) for r in rows],
                                     work=[r["work"] for r in rows])}}


def register():
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language",
        question="Can the per-connection step rule that mastered the bracket tasks be written as data in the strategy language "
                 "(memory per connection, one local rule everywhere), and does it reproduce tasks' result?",
        hypothesis="Written as data, the rule masters the 486-question bracket task with 128 hidden nodes on all five start seeds of t007, "
                   "at the same step count (within 100 steps) and the protected scorer agrees (486 of 486).",
        prediction=PRED, arms={"as_data": "Adam-style step as a kernel; memory m, v per connection and per bias; 128 hidden; rate 0.01"},
        tasks=["e_brackets"], representation="one_hot (identity outputs)", seeds=SEEDS,
        budget={"steps": 20000}, command="taskset -c 13 .venv/bin/python growing_networks/work/language/l017_bracket_step_rule_as_data.py run",
        script="growing_networks/work/language/l017_bracket_step_rule_as_data.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        follows=["t007-brackets-room-or-training"],
        notes="Start network copied from tasks' fastnet (same seeds); the interpreter's own set-up draws would give a different start."))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "register":
        register()
    elif c == "run":
        run_all()
    elif c == "report":
        res = results()
        print(json.dumps(res)[:600]); print(protocol.judge(PRED, res)["verdict"])
        if len(sys.argv) > 2:
            protocol.report(EXPERIMENT_ID, res, notes="Raw: l017_runs.jsonl. Work counts the mastery test every 50 steps.")
