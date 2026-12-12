"""l008: does the order of the same tasks matter? Easy first against hard first; related neighbours against far apart.

Same task SET, four orders: easy_first / hard_first (hard = needs a hidden node alone), near (greedy chain, each task next to
the closest unused one) / far (greedy chain, each next to the farthest). Distance = questions on which two tasks differ, an
answer and its opposite counting as equal (sched_tasks.distance). Three schedules. K = 4 and 6, 40 sets each, one network seed per
set, shared by every arm.

    l008_order.py pilot | register | run | report [record]
"""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import sched_harness as H, sched_tasks as T
from growing_networks.work.language.paired import paired
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l008-order-of-tasks"
KS = [4, 6]
N_SET = 40
BASE = 800_000
SCHEDS = ["seq_pure", "fixed_mix_P2", "slipped_first"]
ORDERS = ["easy_first", "hard_first", "near", "far"]
OUT = HERE / "l008_runs.jsonl"


def make(base, n):
    out = []
    for K in KS:
        rng = np.random.default_rng(base + K)
        for q in range(n):
            h, e = T.draw_set(rng, K)
            r2 = np.random.default_rng(base + 7 * K + q)
            orders = {"easy_first": T.order_easy_first(r2, h, e), "hard_first": T.order_hard_first(r2, h, e),
                      "near": T.order_chain(r2, h + e, True), "far": T.order_chain(r2, h + e, False)}
            out.append(dict(K=K, q=q, orders=orders, seed=base + 1000 * K + q))
    return out


def run_all(base, n, out=None):
    done = set()
    if out and out.exists():
        done = {(r["K"], r["q"], r["order"], r["sched"]) for r in map(json.loads, out.read_text().splitlines()) if r}
    f = open(out, "a") if out else None
    rows = []
    for tr in make(base, n):
        for o in ORDERS:
            for s in SCHEDS:
                if (tr["K"], tr["q"], o, s) in done:
                    continue
                seq = tr["orders"][o]
                r = H.run_trial(H.SCHEDULES[s], seq, tr["seed"], n_in=3)
                row = dict(K=tr["K"], q=tr["q"], order=o, sched=s, seq=list(seq), adj=T.adjacent_distance(seq),
                           **{k: v for k, v in r.items() if k != "K"})
                rows.append(row)
                if f:
                    f.write(json.dumps(row) + "\n"); f.flush()
    return rows


def load():
    return [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]


def table(rows):
    print(f"{'K':>2} {'sched':<14}{'order':<12}{'n':>4}{'adjdist':>8}{'mastered':>9}{'examples':>10}{'hidden':>8}")
    for K in KS:
        for s in SCHEDS:
            for o in ORDERS:
                r = [x for x in rows if x["K"] == K and x["sched"] == s and x["order"] == o]
                if r:
                    print(f"{K:>2} {s:<14}{o:<12}{len(r):>4}{np.mean([x['adj'] for x in r]):>8.2f}"
                          f"{np.mean([x['mastered'] / x['K'] for x in r]):>9.3f}{np.mean([x['examples'] for x in r]):>10.0f}"
                          f"{np.mean([x['hidden'] for x in r]):>8.2f}")


def pair_table(rows):
    for K in KS:
        for s in SCHEDS:
            for a, b in (("easy_first", "hard_first"), ("near", "far")):
                for key, share in (("mastered", True), ("examples", False)):
                    ra = {x["q"]: x for x in rows if x["K"] == K and x["sched"] == s and x["order"] == a}
                    rb = {x["q"]: x for x in rows if x["K"] == K and x["sched"] == s and x["order"] == b}
                    qs = sorted(set(ra) & set(rb))
                    f = (lambda x: x[key] / x["K"]) if share else (lambda x: x[key])
                    d = np.array([f(ra[q]) - f(rb[q]) for q in qs])
                    rng = np.random.default_rng(0)
                    bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
                    print(f"K{K} {s:<14}{a:>10} - {b:<10}{key:>9}: mean {d.mean():+9.3f}  95% [{np.percentile(bs,2.5):+.3f},{np.percentile(bs,97.5):+.3f}]  better {int((d>0).sum())} worse {int((d<0).sum())} (n={len(d)})")


PREDICTION_TEXT = ("Order matters when old tasks are not revisited and stops mattering when they are. With each task mastered once and never "
                   "revisited, four tasks in easy-first order leave at least 1.1 times as many mastered as hard-first, and tasks that sit "
                   "far apart do at least as well as neighbours that are close (close neighbours share the hidden nodes they then "
                   "overwrite). With the slipped task practised first, six tasks end within 5% of each other for easy-first and hard-first. "
                   "Set from a pilot of 8 sets per length on other seeds, which was noisy.")
PRED = {"all": [
    {"measure": "mastered", "arm": "easy_first_seq_pure_K4", "is": ">=", "than_arm": "hard_first_seq_pure_K4", "times": 1.1, "stat": "mean"},
    {"measure": "mastered", "arm": "far_seq_pure_K4", "is": ">=", "than_arm": "near_seq_pure_K4", "times": 1.0, "stat": "mean"},
    {"measure": "mastered", "arm": "easy_first_slipped_first_K6", "is": ">=", "than_arm": "hard_first_slipped_first_K6", "times": 0.95, "stat": "mean"},
    {"measure": "mastered", "arm": "hard_first_slipped_first_K6", "is": ">=", "than_arm": "easy_first_slipped_first_K6", "times": 0.95, "stat": "mean"}]}


def results(rows):
    res = {"arms": {}}
    for K in KS:
        for s in SCHEDS:
            for o in ORDERS:
                r = sorted((x for x in rows if x["K"] == K and x["sched"] == s and x["order"] == o), key=lambda x: x["q"])
                res["arms"][f"{o}_{s}_K{K}"] = dict(mastered=[x["mastered"] / x["K"] for x in r], examples=[x["examples"] for x in r],
                                                    hidden=[x["hidden"] for x in r])
    return res


def register():
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language", question="Does the order of the same tasks change what is mastered at the end, or the cost?",
        hypothesis=PREDICTION_TEXT, prediction=PRED,
        arms={f"{o}_{s}_K{K}": f"order {o}, schedule {s}, {K} tasks" for K in KS for s in SCHEDS for o in ORDERS},
        tasks=["three-input functions, see sched_tasks.py"], representation="signed@0.1", seeds=list(range(N_SET)),
        budget={"cap_per_task_steps": H.CAP, "final_steps": H.FINAL, "sets_per_K": N_SET},
        command="taskset -c 14 .venv/bin/python growing_networks/work/language/l008_order.py run; ... report record",
        script="growing_networks/work/language/l008_order.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
        follows=[ "l007-simple-schedules"], notes=f"{N_SET} sets per K from base seed {BASE}; each set run in all four orders with the same network seed"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        t = time.time()
        rows = run_all(6_000_000, 8)
        table(rows)
        globals()["OUT"] = None
        print(round(time.time() - t), "s")
        # pairs on pilot rows
        import types
        for K in KS:
            for s in SCHEDS:
                for a, b in (("easy_first", "hard_first"), ("near", "far")):
                    d = []
                    for q in range(8):
                        ra = [x for x in rows if x["K"] == K and x["q"] == q and x["sched"] == s and x["order"] == a][0]
                        rb = [x for x in rows if x["K"] == K and x["q"] == q and x["sched"] == s and x["order"] == b][0]
                        d.append((ra["mastered"] - rb["mastered"]) / K)
                    print(f"K{K} {s:<14}{a} - {b}: {np.mean(d):+.3f}")
    elif cmd == "register":
        register()
    elif cmd == "run":
        run_all(BASE, N_SET, OUT)
    elif cmd == "report":
        rows = load(); table(rows); pair_table(rows)
        if PRED:
            j = protocol.judge(PRED, results(rows)); print("verdict:", j["verdict"], json.dumps(j)[:500])
            if len(sys.argv) > 2 and sys.argv[2] == "record":
                protocol.report(EXPERIMENT_ID, results(rows), notes="Per-run detail: growing_networks/work/language/l008_runs.jsonl")
