"""l016: is 'go back only to a task that has slipped' still the cheapest good schedule once LOOKING costs work?

Work = connection uses (work_harness.py): every question put to the network, for practice or only for a look,
costs one use of every connection. Same sequences and seeds for every arm (paired). Representation: signed@0.1,
one output per task. Tasks: sched_tasks.py (three-input functions, half needing a hidden node), K = 4 and 6.
Arms = schedule x look rate x protection. Look rate: 'free' (the old, unpaid way), 1, 5, 25 steps, or 'never'
(the schedule reads no old task). Protection: none / all (freeze every hidden node's incoming strengths at each
arrival, free) / dep (freeze those whose silencing breaks a task; paid).

    taskset -c 13 .venv/bin/python growing_networks/work/language/l016_work_schedules.py register
    taskset -c 13 .venv/bin/python growing_networks/work/language/l016_work_schedules.py run      # resumable
    taskset -c 13 .venv/bin/python growing_networks/work/language/l016_work_schedules.py report [record]
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import sched_harness as H, work_harness as W, sched_tasks as T
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l016-schedules-with-work"
KS = [4, 6]
N_SEQ = 40
BASE = 1_600_000
NEVER = 10 ** 9
OUT = HERE / "l016_runs.jsonl"
PROTECTS = ["none", "all", "dep"]
# (schedule name in sched_harness, label of look rate, look value)
ARMS = [("seq_pure", "never", NEVER), ("seq_mix_0.25", "never", NEVER), ("round_robin", "never", NEVER)]
for s in ("slipped_first", "unfinished_first", "stable_intro"):
    for lab, v in (("free", 0), ("1", 1), ("5", 5), ("25", 25)):
        ARMS.append((s, lab, v))


def arm_name(s, lab, prot, K):
    return f"{s}_L{lab}_{prot}_K{K}"


def trials():
    out = []
    for K in KS:
        rng = np.random.default_rng(BASE + K)
        for q in range(N_SEQ):
            h, e = T.draw_set(rng, K)
            out.append(dict(K=K, q=q, seq=T.order_random(rng, h, e), seed=BASE + 1000 * K + q))
    return out


def run_all():
    done = set()
    if OUT.exists():
        done = {r["arm"] + f"|{r['q']}" for r in map(json.loads, OUT.read_text().splitlines()) if r}
    f = open(OUT, "a")
    for tr in trials():
        for (s, lab, v) in ARMS:
            for prot in PROTECTS:
                a = arm_name(s, lab, prot, tr["K"])
                if f"{a}|{tr['q']}" in done:
                    continue
                r = W.run_trial(H.SCHEDULES[s], tr["seq"], tr["seed"], n_in=3, look=v, protect=prot)
                f.write(json.dumps(dict(arm=a, K=tr["K"], q=tr["q"], sched=s, look=lab, protect=prot, seed=tr["seed"],
                                        **{k: x for k, x in r.items() if k != "K"})) + "\n"); f.flush()


def load():
    return [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]


def by_arm(rows):
    d = {}
    for r in rows:
        d.setdefault(r["arm"], []).append(r)
    return {k: sorted(v, key=lambda x: x["q"]) for k, v in d.items()}


def results(rows):
    res = {"arms": {}}
    for a, r in by_arm(rows).items():
        res["arms"][a] = dict(mastered=[x["mastered"] / x["K"] for x in r], work=[x["work"] for x in r],
                              hidden=[x["hidden"] for x in r], conns=[x["conns"] for x in r],
                              looks=[x["looks"] for x in r], examples=[x["examples"] for x in r])
    # derived paired arm: how far seq_pure is behind slipped_first (L=5) once everything is frozen
    for prot in PROTECTS:
        a = by_arm(rows)
        x, y = a.get(arm_name("seq_pure", "never", prot, 6)), a.get(arm_name("slipped_first", "5", prot, 6))
        if x and y:
            res["arms"][f"gap_pure_minus_slipped5_{prot}_K6"] = dict(
                mastered=[abs(p["mastered"] - q["mastered"]) / 6 for p, q in zip(x, y)])
    return res


PRED = {"all": [
    # looking is not free: the slipped rule looking at every old task each step does 1.5x the work of the same rule with free looks
    {"measure": "work", "arm": "slipped_first_L1_none_K6", "is": ">=", "than_arm": "slipped_first_Lfree_none_K6", "times": 1.5, "stat": "mean"},
    # the slipped rule at look rate 5 still masters at least 1.3x what mastering once and never returning does (l007's result, K=6)
    {"measure": "mastered", "arm": "slipped_first_L5_none_K6", "is": ">=", "than_arm": "seq_pure_Lnever_none_K6", "times": 1.3, "stat": "mean"},
    # and still uses at most 0.7x the work of practising every task at every step
    {"measure": "work", "arm": "slipped_first_L5_none_K6", "is": "<=", "than_arm": "round_robin_Lnever_none_K6", "times": 0.7, "stat": "mean"},
    # with every hidden node frozen at each arrival, mastering once is within 0.05 of the slipped rule on mastery (nothing slips, so looking buys little)
    {"measure": "mastered", "arm": "gap_pure_minus_slipped5_all_K6", "is": "<=", "value": 0.05, "stat": "mean"}]}

TEXT = ("Looking at a task that is not being practised costs work. Predictions (set from a pilot of 4 sequences on other seeds): "
        "(1) the slipped-task rule that looks at every old task every step uses at least 1.5 times the work it uses when looking is free; "
        "(2) with a look every 5 steps it still masters at least 1.3 times as many tasks as mastering once and never returning (six tasks, no protection); "
        "(3) and uses at most 0.7 times the work of practising everything at every step; "
        "(4) when every hidden node is frozen at each arrival, the average gap in tasks mastered between master-once and the slipped rule is at most 0.05 (a share of six).")


def register():
    arms = {}
    for K in KS:
        for (s, lab, v) in ARMS:
            for prot in PROTECTS:
                arms[arm_name(s, lab, prot, K)] = f"{s}; look rate {lab}; protection {prot}; {K} tasks"
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language",
        question="With work (connection uses) as the cost, looking included, is going back only to a slipped task still the cheapest good "
                 "schedule, and does protecting old skills change the answer?",
        hypothesis=TEXT, prediction=PRED, arms=arms,
        tasks=["three-input functions drawn per sequence, see sched_tasks.py"], representation="signed@0.1; one output node per task",
        seeds=list(range(N_SEQ)),
        budget={"cap_per_task_steps": H.CAP, "final_steps": H.FINAL, "sequences_per_K": N_SEQ},
        command="taskset -c 13 .venv/bin/python growing_networks/work/language/l016_work_schedules.py run; ... report record",
        script="growing_networks/work/language/l016_work_schedules.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                "experiment protocol", "verdict calculator"]),
        follows=["l007-simple-schedules"],
        notes=f"{N_SEQ} sequences per K from base seed {BASE}; paired; harness work_harness.py reproduces sched_harness at look=free (test_work.py). "
              "Stall test and growth use only what has been looked at. Final exam is free. Failed runs pay the full tail."))


def table(rows):
    A = by_arm(rows)
    for K in KS:
        for prot in PROTECTS:
            print(f"\nK={K} protection={prot}   (representation signed@0.1, one output per task)")
            print(f"{'schedule':<17}{'look':>6}{'n':>4}{'mastered':>9}{'all':>6}{'work':>11}{'looks':>7}{'hidden':>7}{'conns':>6}{'work/ans':>9}")
            for (s, lab, v) in ARMS:
                r = A.get(arm_name(s, lab, prot, K))
                if not r:
                    continue
                print(f"{s:<17}{lab:>6}{len(r):>4}{np.mean([x['mastered'] / x['K'] for x in r]):>9.3f}"
                      f"{np.mean([x['all_mastered'] for x in r]):>6.2f}{np.mean([x['work'] for x in r]):>11.0f}"
                      f"{np.mean([x['looks'] for x in r]):>7.0f}{np.mean([x['hidden'] for x in r]):>7.2f}"
                      f"{np.mean([x['conns'] for x in r]):>6.1f}{np.mean([x['work_per_answer'] for x in r]):>9.1f}")


def report(record):
    rows = load()
    table(rows)
    res = results(rows)
    j = protocol.judge(PRED, res)
    print("verdict:", j["verdict"], json.dumps(j)[:900])
    if record:
        protocol.report(EXPERIMENT_ID, res, notes="Per-run detail: growing_networks/work/language/l016_runs.jsonl")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register":
        register()
    elif cmd == "run":
        run_all()
    elif cmd == "report":
        report(len(sys.argv) > 2 and sys.argv[2] == "record")
