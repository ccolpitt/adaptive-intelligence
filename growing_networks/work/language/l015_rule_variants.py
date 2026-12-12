"""l015: does the schedule result survive a change of the network rule? (robustness of l007)

Six tasks, 20 NEW sequences (about half hard), schedules master-once, slipped-first, stable-intro, under four network-rule settings:
 base (rate 0.5, new-output strengths 0.3, new-node input strengths 1.0), slow (rate 0.2), small_start (new-output strengths 0.05),
 small_node (new-node input strengths 0.3). Paired within a setting.

    l015_rule_variants.py register | run | report [record]
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import sched_harness as H, sched_tasks as T
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l015-schedule-result-under-other-network-rules"
K, N_SEQ, BASE = 6, 20, 1_500_000
VARIANTS = {"base": {}, "slow": {"rate": 0.2}, "small_start": {"init": 0.05}, "small_node": {"node_scale": 0.3}}
SCHEDS = ["seq_pure", "slipped_first", "stable_intro"]
OUT = HERE / "l015_runs.jsonl"
PRED = {"all": [{"measure": "mastered", "arm": f"slipped_first_{v}", "is": ">=", "than_arm": f"seq_pure_{v}", "times": 1.25, "stat": "mean"}
                for v in VARIANTS]}
TEXT = ("Practising the slipped task first still beats mastering each task once and never returning, by at least a factor 1.25 in tasks mastered at the "
        "end of six, under each of four settings of the network rule (the base rule, a slower step, smaller starting strengths for a new output, smaller "
        "input strengths for a new node).")


def seqs():
    rng = np.random.default_rng(BASE)
    out = []
    for q in range(N_SEQ):
        h, e = T.draw_set(rng, K)
        out.append(dict(q=q, seq=T.order_random(rng, h, e), seed=BASE + q))
    return out


def run():
    done = set()
    if OUT.exists():
        done = {(r["variant"], r["sched"], r["q"]) for r in map(json.loads, OUT.read_text().splitlines()) if r}
    with open(OUT, "a") as f:
        for tr in seqs():
            for v, kw in VARIANTS.items():
                for s in SCHEDS:
                    if (v, s, tr["q"]) in done:
                        continue
                    r = H.run_trial(H.SCHEDULES[s], tr["seq"], tr["seed"], n_in=3, **kw)
                    f.write(json.dumps(dict(variant=v, sched=s, q=tr["q"], **{k: x for k, x in r.items() if k != "K"})) + "\n"); f.flush()


def results(rows):
    arms = {}
    for v in VARIANTS:
        for s in SCHEDS:
            rs = sorted((r for r in rows if r["variant"] == v and r["sched"] == s), key=lambda r: r["q"])
            arms[f"{s}_{v}"] = dict(mastered=[r["mastered"] / K for r in rs], examples=[r["examples"] for r in rs], hidden=[r["hidden"] for r in rs])
    return {"arms": arms}


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register":
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="language", question="Does the schedule ranking in l007 survive other settings of the network rule?",
            hypothesis=TEXT, prediction=PRED, arms={f"{s}_{v}": f"{s} under network rule setting {v}" for v in VARIANTS for s in SCHEDS},
            tasks=["three-input functions, six per sequence"], representation="signed@0.1", seeds=list(range(N_SEQ)),
            budget={"cap_per_task_steps": H.CAP, "final_steps": H.FINAL}, command="taskset -c 14 .venv/bin/python growing_networks/work/language/l015_rule_variants.py run",
            script="growing_networks/work/language/l015_rule_variants.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["l007-simple-schedules"]))
    elif cmd == "run":
        run()
    elif cmd == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]
        for v in VARIANTS:
            for s in SCHEDS:
                rs = [r for r in rows if r["variant"] == v and r["sched"] == s]
                print(f"{v:<12}{s:<15}{len(rs):>3} mastered {np.mean([r['mastered'] / K for r in rs]):.3f}  examples {np.mean([r['examples'] for r in rs]):>7.0f}  hidden {np.mean([r['hidden'] for r in rs]):.2f}")
        j = protocol.judge(PRED, results(rows)); print("verdict:", j["verdict"], json.dumps(j)[:400])
        if len(sys.argv) > 2 and sys.argv[2] == "record":
            protocol.report(EXPERIMENT_ID, results(rows), notes="Detail: growing_networks/work/language/l015_runs.jsonl")
