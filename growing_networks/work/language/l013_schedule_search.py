"""l013: search the space of schedules (sched_space.py, 84 schedules) for one that keeps the tasks and costs fewer examples.

Screening: all 84 schedules, 16 sequences of 6 tasks (about half hard), one network seed per sequence (shared by all).
Pick rule (fixed before running): among schedules whose screening mastered share is at least 0.95, the three with the fewest
examples (ties: fewer hidden nodes, then the order of the space). If fewer than three reach 0.95, the three with the highest
mastered share, ties by fewer examples.
Confirmation: the three picks and the references slipped_first and stable_intro on 40 NEW sequences of 6 tasks and 40 NEW sequences of
4 tasks. The prediction is judged on the 6-task confirmation.

    l013_schedule_search.py register | screen | pick | confirm | report [record]
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import sched_harness as H, sched_tasks as T, sched_space as S
from swarm import protocol

HERE = Path(__file__).parent
EXPERIMENT_ID = "l013-schedule-space-search"
SCREEN_BASE, CONFIRM_BASE = 1_300_000, 1_400_000
N_SCREEN, N_CONFIRM = 16, 40
SCREEN, PICKS, CONFIRM = HERE / "l013_screen.jsonl", HERE / "l013_picks.json", HERE / "l013_confirm.jsonl"
REFS = ["slipped_first", "stable_intro"]


def seqs(base, K, n):
    rng = np.random.default_rng(base + K)
    out = []
    for q in range(n):
        h, e = T.draw_set(rng, K)
        out.append(dict(q=q, seq=T.order_random(rng, h, e), seed=base + 1000 * K + q))
    return out


def append_runs(path, arms, base, K, n):
    done = set()
    if path.exists():
        done = {(r["arm"], r["K"], r["q"]) for r in map(json.loads, path.read_text().splitlines()) if r}
    with open(path, "a") as f:
        for tr in seqs(base, K, n):
            for nm, g in arms.items():
                if (nm, K, tr["q"]) in done:
                    continue
                r = H.run_trial(S.make(g), tr["seq"], tr["seed"], n_in=3)
                f.write(json.dumps(dict(arm=nm, K=K, q=tr["q"], genome=g, **{k: v for k, v in r.items() if k != "K"})) + "\n"); f.flush()


def load(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def summarize(rows, key="arm"):
    by = {}
    for r in rows:
        by.setdefault(r[key], []).append(r)
    out = {}
    for a, rs in by.items():
        out[a] = dict(n=len(rs), mastered=float(np.mean([x["mastered"] / x["K"] for x in rs])), examples=float(np.mean([x["examples"] for x in rs])),
                      hidden=float(np.mean([x["hidden"] for x in rs])), all=float(np.mean([x["all_mastered"] for x in rs])), genome=rs[0]["genome"])
    return out


def pick():
    summ = summarize(load(SCREEN))
    order = {S.name(g): i for i, g in enumerate(S.space())}
    ok = [a for a, v in summ.items() if v["mastered"] >= 0.95]
    if len(ok) >= 3:
        best = sorted(ok, key=lambda a: (summ[a]["examples"], summ[a]["hidden"], order[a]))[:3]
    else:
        best = sorted(summ, key=lambda a: (-summ[a]["mastered"], summ[a]["examples"], order[a]))[:3]
    PICKS.write_text(json.dumps({"picked": best, "genomes": {a: summ[a]["genome"] for a in best}, "n_reaching_095": len(ok)}, indent=1))
    return best, summ


PRED = {"all": [
    {"measure": "mastered", "arm": "best_screened", "is": ">=", "than_arm": "slipped_first", "times": 0.95, "stat": "mean"},
    {"measure": "examples", "arm": "best_screened", "is": "<=", "than_arm": "slipped_first", "times": 0.9, "stat": "mean"}]}
TEXT = ("Among the 84 schedules in the space there is one that keeps at least 95% as many of six tasks mastered as practising the slipped task first "
        "(slipped_first) and uses at most 0.9 times its examples, found by screening on 16 sequences and confirmed on 40 new ones. I do not know "
        "whether it exists: slipped_first is already one of the cheapest in l007, and a screening winner is the best of 84 noisy means, so some "
        "of its advantage on the screening sequences will not survive the confirmation.")


def confirm_arms():
    p = json.loads(PICKS.read_text())
    arms = {"best_screened": p["genomes"][p["picked"][0]], "second_screened": p["genomes"][p["picked"][1]],
            "third_screened": p["genomes"][p["picked"][2]]}
    arms.update({r: S.NAMED[r] for r in REFS})
    return arms


def results(rows):
    res = {"arms": {}}
    for a in ("best_screened", "second_screened", "third_screened") + tuple(REFS):
        rs = sorted((r for r in rows if r["arm"] == a and r["K"] == 6), key=lambda r: r["q"])
        res["arms"][a] = dict(mastered=[r["mastered"] / r["K"] for r in rs], examples=[r["examples"] for r in rs], hidden=[r["hidden"] for r in rs])
    return res


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register":
        protocol.register(dict(
            id=EXPERIMENT_ID, agent="language", question="Is there a schedule in the space of 84 that is cheaper than practising the slipped task first, without losing tasks?",
            hypothesis=TEXT, prediction=PRED,
            arms={"best_screened": "the cheapest schedule with screening mastered >= 0.95", "second_screened": "second", "third_screened": "third",
                  "slipped_first": "reference", "stable_intro": "reference"},
            tasks=["three-input functions, six per sequence, see sched_tasks.py"], representation="signed@0.1", seeds=list(range(N_CONFIRM)),
            budget={"cap_per_task_steps": H.CAP, "final_steps": H.FINAL, "screen_sequences": N_SCREEN, "confirm_sequences": N_CONFIRM},
            command="taskset -c 14 .venv/bin/python growing_networks/work/language/l013_schedule_search.py screen; pick; confirm; report record",
            script="growing_networks/work/language/l013_schedule_search.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]),
            follows=["l007-simple-schedules", "l009-introduction-speed"],
            notes=f"screen base seed {SCREEN_BASE}, confirm base {CONFIRM_BASE}; pick rule in the module docstring"))
    elif cmd == "screen":
        append_runs(SCREEN, {S.name(g): g for g in S.space()}, SCREEN_BASE, 6, N_SCREEN)
    elif cmd == "pick":
        best, summ = pick()
        print("picked:", best)
        for a in sorted(summ, key=lambda a: (-summ[a]["mastered"], summ[a]["examples"])):
            v = summ[a]
            print(f"{a:<75}{v['mastered']:>7.3f}{v['all']:>6.2f}{v['examples']:>9.0f}{v['hidden']:>6.2f}")
    elif cmd == "confirm":
        arms = confirm_arms()
        append_runs(CONFIRM, arms, CONFIRM_BASE, 6, N_CONFIRM)
        append_runs(CONFIRM, arms, CONFIRM_BASE, 4, N_CONFIRM)
    elif cmd == "report":
        rows = load(CONFIRM)
        for K in (6, 4):
            print("confirmation, K =", K)
            for a, v in summarize([r for r in rows if r["K"] == K]).items():
                print(f"  {a:<17}{v['n']:>4} mastered {v['mastered']:.3f} all {v['all']:.2f} examples {v['examples']:.0f} hidden {v['hidden']:.2f}   {S.name(v['genome'])}")
        j = protocol.judge(PRED, results(rows)); print("verdict:", j["verdict"], json.dumps(j))
        if len(sys.argv) > 2 and sys.argv[2] == "record":
            protocol.report(EXPERIMENT_ID, results(rows), notes="Screening: l013_screen.jsonl, picks: l013_picks.json, confirmation: l013_confirm.jsonl")
