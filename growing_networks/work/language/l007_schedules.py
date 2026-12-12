"""l007: which simple schedule keeps the most tasks, and at what cost? (network rule fixed)

Tasks: functions of three inputs (sched_tasks.py), about half of each sequence of the 7 that need a hidden
node. Sequence lengths K = 2, 3, 4, 6. For each K, N_SEQ random sets in random order; one network seed per
sequence; every schedule runs on the SAME sequences and seeds (paired). Measures, per run: tasks mastered at
the end (share of K), examples used, hidden nodes, connections.

    taskset -c 14 .venv/bin/python growing_networks/work/language/l007_schedules.py pilot     # other seeds, not recorded
    taskset -c 14 .venv/bin/python growing_networks/work/language/l007_schedules.py register
    taskset -c 14 .venv/bin/python growing_networks/work/language/l007_schedules.py run       # resumable
    taskset -c 14 .venv/bin/python growing_networks/work/language/l007_schedules.py report record
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import sched_harness as H, sched_tasks as T
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l007-simple-schedules"
KS = [2, 3, 4, 6]
N_SEQ = 40
BASE = 700_000
SCHEDS = ["seq_pure", "seq_mix_0.25", "round_robin", "fixed_mix_P2", "fastest", "slipped_first", "stable_intro"]
OUT = HERE / "l007_runs.jsonl"


def trials(base, n):
    out = []
    for K in KS:
        rng = np.random.default_rng(base + K)
        for q in range(n):
            h, e = T.draw_set(rng, K)
            out.append(dict(K=K, q=q, seq=T.order_random(rng, h, e), seed=base + 1000 * K + q))
    return out


def run_all(base, n, out=None, tag=""):
    done = set()
    if out and out.exists():
        done = {(r["K"], r["q"], r["sched"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    f = open(out, "a") if out else None
    rows = []
    for tr in trials(base, n):
        for s in SCHEDS:
            if (tr["K"], tr["q"], s) in done:
                continue
            r = H.run_trial(H.SCHEDULES[s], tr["seq"], tr["seed"], n_in=3)
            row = dict(K=tr["K"], q=tr["q"], sched=s, seq=list(tr["seq"]), seed=tr["seed"], **{k: v for k, v in r.items() if k != "K"})
            rows.append(row)
            if f:
                f.write(json.dumps(row) + "\n"); f.flush()
    return rows


def load(out):
    return [json.loads(l) for l in out.read_text().splitlines() if l.strip()]


def table(rows):
    print(f"{'K':>2} {'schedule':<14}{'n':>4}{'mastered':>9}{'all':>6}{'examples':>10}{'hidden':>8}{'conns':>7}")
    for K in KS:
        for s in SCHEDS:
            r = [x for x in rows if x["K"] == K and x["sched"] == s]
            if not r:
                continue
            print(f"{K:>2} {s:<14}{len(r):>4}{np.mean([x['mastered'] / x['K'] for x in r]):>9.3f}"
                  f"{np.mean([x['all_mastered'] for x in r]):>6.2f}{np.mean([x['examples'] for x in r]):>10.0f}"
                  f"{np.mean([x['hidden'] for x in r]):>8.2f}{np.mean([x['conns'] for x in r]):>7.1f}")


PREDICTION_TEXT = ("With few tasks the schedule hardly matters (at two tasks every schedule leaves at least 95% mastered). With six "
                   "tasks, practising old tasks matters: bringing in the next task only when every task so far has been mastered for 20 "
                   "steps in a row, and practising any that slip (stable_intro), leaves at least 1.3 times as many tasks mastered as "
                   "mastering each task once and never returning (seq_pure), and does it with at most 0.7 times the examples of "
                   "practising every task at every step (round_robin). Set from a pilot of 5 sequences per length on other seeds.")
PRED = {"all": [
    {"measure": "mastered", "arm": "seq_pure_K2", "is": ">=", "value": 0.95, "stat": "mean"},
    {"measure": "mastered", "arm": "stable_intro_K6", "is": ">=", "than_arm": "seq_pure_K6", "times": 1.3, "stat": "mean"},
    {"measure": "examples", "arm": "stable_intro_K6", "is": "<=", "than_arm": "round_robin_K6", "times": 0.7, "stat": "mean"}]}


def register():
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language",
        question="With the network rule fixed, which simple schedule leaves the most tasks mastered at the end, and how many "
                 "examples does it cost?",
        hypothesis=PREDICTION_TEXT,
        prediction=PRED,
        arms={f"{s}_K{K}": f"schedule {s} on sequences of {K} tasks (grow_when_stalled network rule, see sched_harness.py)"
              for K in KS for s in SCHEDS},
        tasks=["three-input functions drawn per sequence, see sched_tasks.py"], representation="signed@0.1",
        seeds=list(range(N_SEQ)),
        budget={"cap_per_task_steps": H.CAP, "final_steps": H.FINAL, "sequences_per_K": N_SEQ},
        command="taskset -c 14 .venv/bin/python growing_networks/work/language/l007_schedules.py run; ... report record",
        script="growing_networks/work/language/l007_schedules.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                "experiment protocol", "verdict calculator"]),
        follows=["l005-removal-in-a-sequence"],
        notes=f"{N_SEQ} sequences per K from base seed {BASE}; same sequences and seeds for every schedule; looking at scores is free (assumed)"))


def results(rows):
    res = {"arms": {}}
    for K in KS:
        for s in SCHEDS:
            r = sorted((x for x in rows if x["K"] == K and x["sched"] == s), key=lambda x: x["q"])
            res["arms"][f"{s}_K{K}"] = dict(
                mastered=[x["mastered"] / x["K"] for x in r], examples=[x["examples"] for x in r],
                hidden=[x["hidden"] for x in r], conns=[x["conns"] for x in r])
    return res


def report(record):
    rows = load(OUT)
    table(rows)
    res = results(rows)
    j = protocol.judge(PRED, res)
    print("verdict:", j["verdict"], json.dumps(j)[:600])
    if record:
        protocol.report(EXPERIMENT_ID, res, notes="Per-run detail: growing_networks/work/language/l007_runs.jsonl")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        t = time.time()
        rows = run_all(5_000_000, 5)
        table(rows)
        print(round(time.time() - t), "s")
    elif cmd == "register":
        register()
    elif cmd == "run":
        run_all(BASE, N_SEQ, OUT)
    elif cmd == "report":
        report(len(sys.argv) > 2 and sys.argv[2] == "record")
