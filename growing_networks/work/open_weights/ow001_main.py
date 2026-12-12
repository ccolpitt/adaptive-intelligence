"""ow001: open weights with review against freezing, 8, 16 and 32 tasks taught one after
another to one network, on random tasks and on related tasks (later tasks built from
earlier ones by a logic operation). See ow.py for the network, arms and work ledger.

    python growing_networks/work/open_weights/ow001_main.py --dry    # run and print only
    python growing_networks/work/open_weights/ow001_main.py          # register, run, report

Seeds 100-109 (settings were chosen on seed 0 only). Representation: signed
(+1/-1 inputs), output read by the sign of a logit trained with cross-entropy.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import ow  # noqa: E402

EXP = "ow001-open-weights-vs-freezing"
SEEDS = list(range(100, 110))
NS = [8, 16, 32]
FAMS = ["random", "related"]
ARMS = {
    "together": ("together", {}),
    "freeze": ("freeze", {}),
    "review": ("review", {"test_every": 10}),
    "mixed": ("mixed", {"k": 2, "policy": "rr"}),
    "joint2": ("joint", {"jk": 2}),
    "joint4": ("joint", {"jk": 4}),
    "joint8": ("joint", {"jk": 8}),
}
OPEN = ["review", "mixed", "joint2", "joint4", "joint8"]


def run_all(arms=ARMS, seeds=SEEDS, ns=NS, fams=FAMS, cap=None, out=None):
    rows = []
    for fam in fams:
        for n in ns:
            for seed in seeds:
                for name, (arm, P) in arms.items():
                    c = cap(fam, n, seed) if callable(cap) else (cap or 10 ** 9)
                    r = ow.run(arm, fam, n, seed, P, cap=c)
                    rows.append({k: r[k] for k in ("family", "n", "seed", "kept", "hidden", "compute",
                                                   "memory", "steps", "final_params")} | {"arm": name, "fails": len(r["fails"])})
    # combined work against the freeze arm of the same family, n and seed
    ref = {(r["family"], r["n"], r["seed"]): r for r in rows if r["arm"] == "freeze"}
    for r in rows:
        f = ref.get((r["family"], r["n"], r["seed"]))
        r["work"] = 0.6 * r["compute"] / f["compute"] + 0.4 * r["memory"] / f["memory"] if f else None
    if out:
        Path(out).write_text(json.dumps(rows))
    return rows


def best_open(rows, fam, n, seed):
    c = [r for r in rows if r["family"] == fam and r["n"] == n and r["seed"] == seed and r["arm"] in OPEN]
    return sorted(c, key=lambda r: (-r["kept"], r["work"]))[0]


def results_dict(rows):
    res = {"arms": {}}
    for r in rows:
        a = res["arms"].setdefault(r["arm"], {})
        for m in ("kept", "hidden", "compute", "memory", "work", "final_params"):
            a.setdefault(f"{m}:{r['family']}:{r['n']}", []).append(r[m])
    for fam in FAMS:
        for n in NS:
            for seed in SEEDS:
                b = best_open(rows, fam, n, seed)
                a = res["arms"].setdefault("best_open", {})
                a.setdefault(f"kept:{fam}:{n}", []).append(b["kept"])
                a.setdefault(f"work:{fam}:{n}", []).append(b["work"])
    return res


def table(rows, ns=NS, fams=FAMS, arms=None):
    arms = arms or list(dict.fromkeys(r["arm"] for r in rows))
    lines = []
    med = statistics.median
    for fam in fams:
        for n in ns:
            lines.append(f"\n{fam} tasks, {n} taught (medians over {len(set(r['seed'] for r in rows))} seeds; work: freeze = 1)")
            lines.append(f"{'arm':<10}{'all kept':>9}{'kept':>6}{'hidden':>8}{'compute':>11}{'memory':>8}{'net size':>9}{'work':>7}")
            for a in arms:
                rr = [r for r in rows if r["family"] == fam and r["n"] == n and r["arm"] == a]
                if not rr:
                    continue
                allk = sum(r["kept"] == n for r in rr)
                lines.append(f"{a:<10}{allk:>5}/{len(rr):<3}{med([r['kept'] for r in rr]):>6g}{med([r['hidden'] for r in rr]):>8g}"
                             f"{med([r['compute'] for r in rr]):>11.3g}{med([r['memory'] for r in rr]):>8g}"
                             f"{med([r['final_params'] for r in rr]):>9g}{med([r['work'] for r in rr]):>7.2f}")
    return "\n".join(lines)


PREDICTION = {"all": [
    # The person's hypothesis, stated generously: the best open-weights arm on each run
    # (most tasks kept, then least work) keeps at least as many tasks as freezing and
    # costs less combined work, at 16 and 32 tasks, on both families.
    *[{"measure": f"kept:{f}:{n}", "arm": "best_open", "is": ">=", "than_arm": "freeze"} for f in FAMS for n in (16, 32)],
    *[{"measure": f"work:{f}:{n}", "arm": "best_open", "is": "<", "value": 1.0} for f in FAMS for n in (16, 32)],
]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    if not args.dry:
        from swarm import protocol
        protocol.register(dict(
            id=EXP, agent="open-weights",
            question="Taught 8, 16 and 32 tasks one after another, does keeping weights open and "
                     "reviewing old tasks keep as many tasks as freezing, for less work?",
            hypothesis="The person's hypothesis: open weights with review win on tasks kept and on work. "
                       "My expectation from one pilot seed: freezing keeps every task for the least compute; "
                       "open arms keep every task too, with fewer hidden nodes on related tasks, but cost more.",
            prediction=PREDICTION,
            arms={"together": "all tasks taught together from the start, grow on stall, prune (the mark; not sequential)",
                  "freeze": "after each task: cut its unneeded connections, freeze every hidden node it reads",
                  "review": "nothing frozen; test old tasks every 10 steps, train slipped ones with the new task",
                  "mixed": "nothing frozen; each step trains the new task and 2 old tasks round-robin",
                  "joint2/4/8": "nothing frozen; new task alone, then after every k tasks teach all together and prune",
                  "best_open": "per run, the open arm with most tasks kept then least work (selected after the fact)"},
            tasks=[f"{f} x {n}" for f in FAMS for n in NS], representation="signed (+1/-1), cross-entropy on a logit",
            seeds=SEEDS, budget={"max_steps_per_phase": 3000, "joint_phase": 6000, "together": 12000,
                                 "optimiser": "Adam lr 0.05", "stall_window": 50},
            command="taskset -c 0 .venv/bin/python growing_networks/work/open_weights/ow001_main.py",
            script="growing_networks/work/open_weights/ow001_main.py",
            components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
            notes="Own network code (growing_networks/work/open_weights/ow.py), not the core network; "
                  "work = 0.6 compute/compute_freeze + 0.4 peak memory/peak memory_freeze, per run.",
        ))
    rows = run_all(out=HERE / "ow001_rows.json")
    print(table(rows))
    res = results_dict(rows)
    (HERE / "ow001_results.json").write_text(json.dumps(res))
    if not args.dry:
        from swarm import protocol
        e = protocol.report(EXP, res, agent="open-weights",
                            notes="best_open is chosen per run after the fact, which favours the hypothesis.")
        print("verdict", e["verdict"], json.dumps(e["judge"])[:2000])
    else:
        from swarm import protocol
        print(json.dumps(protocol.judge(PREDICTION, res))[:2000])


if __name__ == "__main__":
    main()
