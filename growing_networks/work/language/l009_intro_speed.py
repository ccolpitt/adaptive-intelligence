"""l009: how fast can new tasks be brought in? The next task arrives every T steps whatever has been mastered (T = 5 ... 200),
against the schedule's own rule (next task only when the newest is mastered, or 400 steps). Six tasks, 40 sequences of three-input
functions (half hard), three schedules (practise the slipped task first; practise every task that is not mastered; fixed mix every 2nd step), paired.

    l009_intro_speed.py pilot | register | run | report [record]
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import sched_harness as H, sched_tasks as T
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l009-introduction-speed"
K = 6
N_SEQ = 40
BASE = 900_000
SCHEDS = ["slipped_first", "unfinished_first", "fixed_mix_P2"]
EVERY = [5, 10, 25, 50, 100, 200, None]
OUT = HERE / "l009_runs.jsonl"


def arm(s, e):
    return f"{s}_every{e if e else 'gated'}"


def seqs(base, n):
    rng = np.random.default_rng(base)
    out = []
    for q in range(n):
        h, e = T.draw_set(rng, K)
        out.append(dict(q=q, seq=T.order_random(rng, h, e), seed=base + q))
    return out


def run_all(base, n, out=None):
    done = set()
    if out and out.exists():
        done = {(r["q"], r["arm"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    f = open(out, "a") if out else None
    rows = []
    for tr in seqs(base, n):
        for s in SCHEDS:
            for e in EVERY:
                if (tr["q"], arm(s, e)) in done:
                    continue
                r = H.run_trial(H.SCHEDULES[s], tr["seq"], tr["seed"], n_in=3, intro_every=e)
                row = dict(q=tr["q"], arm=arm(s, e), sched=s, every=e, seq=list(tr["seq"]), **r)
                rows.append(row)
                if f:
                    f.write(json.dumps(row) + "\n"); f.flush()
    return rows


def table(rows):
    print(f"{'schedule':<14}{'every':>7}{'n':>4}{'mastered':>9}{'all':>6}{'examples':>10}{'steps':>7}{'hidden':>8}")
    for s in SCHEDS:
        for e in EVERY:
            r = [x for x in rows if x["arm"] == arm(s, e)]
            if r:
                print(f"{s:<14}{str(e or 'gated'):>7}{len(r):>4}{np.mean([x['mastered'] / K for x in r]):>9.3f}"
                      f"{np.mean([x['all_mastered'] for x in r]):>6.2f}{np.mean([x['examples'] for x in r]):>10.0f}"
                      f"{np.mean([x['steps'] for x in r]):>7.0f}{np.mean([x['hidden'] for x in r]):>8.2f}")


def results(rows):
    res = {"arms": {}}
    for s in SCHEDS:
        for e in EVERY:
            r = sorted((x for x in rows if x["arm"] == arm(s, e)), key=lambda x: x["q"])
            res["arms"][arm(s, e)] = dict(mastered=[x["mastered"] / K for x in r], examples=[x["examples"] for x in r],
                                          steps=[x["steps"] for x in r], hidden=[x["hidden"] for x in r])
    return res


PREDICTION_TEXT = ("How early a task can be brought in depends on whether tasks that are not yet mastered stay in the practice. If every task that "
                   "is not mastered keeps being practised (unfinished_first), bringing in a new task every 5 steps leaves at least 90% as many "
                   "tasks mastered at the end as waiting for mastery, and costs at least 1.1 times the examples. If only tasks that were mastered "
                   "and slipped are revisited (slipped_first), an unmastered task is dropped for good, and bringing in a task every 50 steps "
                   "leaves at most 80% as many mastered as waiting. Set from a pilot of 8 sequences on other seeds "
                   "(0.94 vs 0.96; 6,653 vs 5,043 examples; 0.52 vs 0.94).")
PRED = {"all": [
    {"measure": "mastered", "arm": "unfinished_first_every5", "is": ">=", "than_arm": "unfinished_first_everygated", "times": 0.9, "stat": "mean"},
    {"measure": "examples", "arm": "unfinished_first_every5", "is": ">=", "than_arm": "unfinished_first_everygated", "times": 1.1, "stat": "mean"},
    {"measure": "mastered", "arm": "slipped_first_every50", "is": "<=", "than_arm": "slipped_first_everygated", "times": 0.8, "stat": "mean"}]}


def register():
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language", question="How early can the next task be brought in before it costs more than it saves?",
        hypothesis=PREDICTION_TEXT, prediction=PRED,
        arms={arm(s, e): f"schedule {s}; next task every {e} steps regardless" if e else f"schedule {s}; next task by the schedule's own rule"
              for s in SCHEDS for e in EVERY},
        tasks=["three-input functions, see sched_tasks.py"], representation="signed@0.1", seeds=list(range(N_SEQ)),
        budget={"cap_per_task_steps": H.CAP, "final_steps": H.FINAL, "sequences": N_SEQ, "K": K},
        command="taskset -c 14 .venv/bin/python growing_networks/work/language/l009_intro_speed.py run; ... report record",
        script="growing_networks/work/language/l009_intro_speed.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        follows=["l007-simple-schedules"], notes=f"{N_SEQ} sequences from base seed {BASE}, same sequences and seeds in every arm"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        t = time.time(); rows = run_all(7_000_000, 8); table(rows); print(round(time.time() - t), "s")
    elif cmd == "register":
        register()
    elif cmd == "run":
        run_all(BASE, N_SEQ, OUT)
    elif cmd == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
        table(rows)
        if PRED:
            j = protocol.judge(PRED, results(rows)); print("verdict:", j["verdict"], json.dumps(j)[:500])
            if len(sys.argv) > 2 and sys.argv[2] == "record":
                protocol.report(EXPERIMENT_ID, results(rows), notes="Per-run detail: growing_networks/work/language/l009_runs.jsonl")
