"""l003: which rule families does a random strategy need to master 'same'?

A survey of random strategies from grammar.py (single-task frame, up to 3
optional rules), each run on the task 'same' on 3 seeds with a budget of 1000
steps. Results are appended to l003_runs.jsonl one strategy at a time, so a
stopped run resumes where it stopped.

    taskset -c 11 .venv/bin/python growing_networks/work/language/l003_survey.py run     # run (resumable)
    taskset -c 11 .venv/bin/python growing_networks/work/language/l003_survey.py report  # register-free summary + record
"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import representations, tasks
from growing_networks.work.language import gnlang, grammar
from swarm import protocol

HERE = Path(__file__).parent
OUT = HERE / "l003_runs.jsonl"
EXPERIMENT_ID = "l003-what-reaches-the-smallest-network"
N = 1500
SEEDS = [0, 1, 2]
STEPS = 1000
MAX_RULES = 3
BASE = 50_000


GROW = ("grow_node", "grow_aligned_node")


def smallest(x):
    """Mastered 'same' with the smallest possible network: 1 hidden node, 5 connections."""
    return int(x["mastered"] == 1 and x["hidden"] == 1 and x["connections"] == 5)


def arm_of(fams):
    if not any(f in GROW for f in fams):
        return None
    return "grow_and_prune_by_trial" if "prune_by_trial" in fams else "grow_without_prune_by_trial"


PRED = {"all": [
    {"measure": "at_smallest", "arm": "grow_and_prune_by_trial", "is": ">", "than_arm": "grow_without_prune_by_trial",
     "times": 1.0, "stat": "mean"},
    {"measure": "mastered", "arm": "grow_and_prune_by_trial", "is": ">=", "value": 0.5, "stat": "mean"}]}


def register():
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language",
        question="Among random strategies that can grow a node, which ones end on the smallest network for 'same' "
                 "(1 hidden node, 5 connections), and does removal by trial on a copy matter?",
        hypothesis="Growth alone often over-builds (g000 uses 2 to 3 hidden nodes on about half the seeds). Strategies "
                   "that also remove parts by trial on a copy (prune_by_trial) reach the smallest network more often "
                   "than strategies that grow without it, and still master the task on at least half the runs.",
        prediction=PRED,
        arms={"grow_and_prune_by_trial": "random strategies with a grow_node or grow_aligned_node family and prune_by_trial",
              "grow_without_prune_by_trial": "random strategies with a grow family and no prune_by_trial"},
        tasks=["same@0.1"], representation="signed@0.1", seeds=SEEDS,
        budget={"steps": STEPS, "passes": 20000, "strategies": N, "max_rules": MAX_RULES},
        command="taskset -c 11 .venv/bin/python growing_networks/work/language/l003_survey.py run; ... report record",
        script="growing_networks/work/language/l003_survey.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                "experiment protocol", "verdict calculator"]),
        follows=["l001-which-families-matter"],
        notes=f"strategies are grammar.draw({BASE}+i, {MAX_RULES}, 'single') (grammar 0.2) for i in 0..{N-1}"))


def run():
    done = set()
    if OUT.exists():
        done = {json.loads(l)["i"] for l in OUT.read_text().splitlines() if l.strip()}
    with open(OUT, "a") as f:
        for i in range(N):
            if i in done:
                continue
            s = grammar.draw(BASE + i, MAX_RULES, "single")
            rows = []
            for seed in SEEDS:
                r = gnlang.run(s, [tasks.SAME], representations.SIGNED, seed, {"steps": STEPS, "passes": 20000})
                rows.append({k: r[k] for k in ("steps_to_mastery", "mastered", "hidden", "connections", "passes")})
            f.write(json.dumps({"i": i, "families": [n for n, _ in s["genome"]["choices"]],
                                "header": s["genome"]["header"], "runs": rows}) + "\n")
            f.flush()


def rows():
    return [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]


def report(record):
    R = rows()
    fams = [f[0] for f in grammar.FAMILIES]
    def rate(r, key=lambda x: x["mastered"]): return sum(key(x) for x in r["runs"]) / len(r["runs"])
    print("strategies:", len(R), " mastery rate %.3f  smallest-network rate %.3f" % (
        sum(map(rate, R)) / len(R), sum(rate(r, smallest) for r in R) / len(R)))
    print(f"{'family':<28}{'with n':>7}{'mastered':>10}{'smallest':>10}{'without n':>11}{'mastered':>10}{'smallest':>10}")
    for fam in fams:
        w = [r for r in R if fam in r["families"]]; wo = [r for r in R if fam not in r["families"]]
        f = lambda L, k=None: sum(rate(r, k or (lambda x: x["mastered"])) for r in L) / max(len(L), 1)
        print(f"{fam:<28}{len(w):>7}{f(w):>10.3f}{f(w, smallest):>10.3f}{len(wo):>11}{f(wo):>10.3f}{f(wo, smallest):>10.3f}")
    g = [r for r in R if any(x in GROW for x in r["families"])]
    print("among strategies with a grow family: n =", len(g))
    for fam in fams:
        if fam in GROW: continue
        w = [r for r in g if fam in r["families"]]; wo = [r for r in g if fam not in r["families"]]
        f = lambda L, k=None: sum(rate(r, k or (lambda x: x["mastered"])) for r in L) / max(len(L), 1)
        print(f"  {fam:<28} with: n={len(w):>4} mastered {f(w):.3f} smallest {f(w, smallest):.3f}   without: n={len(wo):>4} mastered {f(wo):.3f} smallest {f(wo, smallest):.3f}")
    # the smallest strategies found: those with the best smallest-network rate and cheapest passes
    best = sorted((r for r in R if rate(r, smallest) == 1.0), key=lambda r: sum(x["passes"] for x in r["runs"]))
    print("strategies at the smallest network on 3 of 3 seeds:", len(best), "; by cheapest first:")
    for r in best[:8]:
        print("   ", r["families"], r["header"], "passes", [x["passes"] for x in r["runs"]])
    if record:
        res = {"arms": {a: {"at_smallest": [], "mastered": []} for a in ("grow_and_prune_by_trial", "grow_without_prune_by_trial")}}
        for r in R:
            a = arm_of(r["families"])
            if a:
                res["arms"][a]["at_smallest"].append(rate(r, smallest)); res["arms"][a]["mastered"].append(rate(r))
        j = protocol.judge(PRED, res)
        print("verdict:", j["verdict"], {a: (len(v["mastered"]), sum(v["at_smallest"]) / max(len(v["at_smallest"]), 1)) for a, v in res["arms"].items()})
        protocol.report(EXPERIMENT_ID, res, notes="Per-strategy detail: growing_networks/work/language/l003_runs.jsonl")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register": register()
    elif cmd == "run": run()
    elif cmd == "report": report(len(sys.argv) > 2 and sys.argv[2] == "record")
