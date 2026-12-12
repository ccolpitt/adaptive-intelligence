"""l004: which rule families does a random strategy need to master 'same'?

A survey of random strategies from grammar.py (single-task frame, up to 3
optional rules), each run on the task 'same' on 3 seeds with a budget of 1000
steps. Results are appended to l004_runs.jsonl one strategy at a time, so a
stopped run resumes where it stopped.

    taskset -c 11 .venv/bin/python growing_networks/work/language/l004_survey.py run     # run (resumable)
    taskset -c 11 .venv/bin/python growing_networks/work/language/l004_survey.py report  # register-free summary + record
"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import representations, tasks
from growing_networks.work.language import gnlang, grammar
from swarm import protocol

HERE = Path(__file__).parent
OUT = HERE / "l004_runs.jsonl"
EXPERIMENT_ID = "l004-keeping-skills-in-a-sequence"
N = 600
SEEDS = [0, 1, 2]
STEPS = 1500
MAX_RULES = 3
BASE = 90_000


GROW = ("grow_node", "grow_aligned_node")


def kept_all(x):
    """The run ended with all three tasks mastered at once."""
    return int(x["mastered"] == 1)


def arm_of(fams):
    if not any(f in GROW for f in fams):
        return None
    return "grow_and_freeze_old" if "freeze_what_old_tasks_use" in fams else "grow_without_freeze_old"


PRED = {"all": [
    {"measure": "kept_all", "arm": "grow_and_freeze_old", "is": ">", "than_arm": "grow_without_freeze_old",
     "times": 1.0, "stat": "mean"},
    {"measure": "kept_all", "arm": "grow_and_freeze_old", "is": ">=", "value": 0.5, "stat": "mean"}]}


def register():
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language",
        question="In a sequence of three tasks (same, then and, then or) on one network with an output per task, does the "
                 "family 'freeze what old tasks use' make random strategies end with all three mastered at once?",
        hypothesis="Learning a new task moves hidden nodes an old task relies on; setting the plasticity of connections into "
                   "those nodes to zero or one half when a task arrives protects them. Among strategies that can grow, those "
                   "with this family end with all three tasks mastered more often than those without, and on at least half the runs.",
        prediction=PRED,
        arms={"grow_and_freeze_old": "random sequence-frame strategies with a grow family and freeze_what_old_tasks_use",
              "grow_without_freeze_old": "random sequence-frame strategies with a grow family and without it"},
        tasks=["same@0.1", "and@0.1", "or@0.1"], representation="signed@0.1", seeds=SEEDS,
        budget={"steps": STEPS, "passes": 30000, "strategies": N, "max_rules": MAX_RULES},
        command="taskset -c 11 .venv/bin/python growing_networks/work/language/l004_survey.py run; ... report record",
        script="growing_networks/work/language/l004_survey.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                "experiment protocol", "verdict calculator"]),
        follows=["l003-what-reaches-the-smallest-network"],
        notes=f"strategies are grammar.draw({BASE}+i, {MAX_RULES}, 'sequence') (grammar 0.2) for i in 0..{N-1}"))


def run():
    done = set()
    if OUT.exists():
        done = {json.loads(l)["i"] for l in OUT.read_text().splitlines() if l.strip()}
    with open(OUT, "a") as f:
        for i in range(N):
            if i in done:
                continue
            s = grammar.draw(BASE + i, MAX_RULES, "sequence")
            rows = []
            for seed in SEEDS:
                r = gnlang.run(s, [tasks.SAME, tasks.AND, tasks.OR], representations.SIGNED, seed, {"steps": STEPS, "passes": 30000})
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
    print("strategies:", len(R), " mastery rate %.3f  kept-all rate %.3f" % (
        sum(map(rate, R)) / len(R), sum(rate(r, kept_all) for r in R) / len(R)))
    print(f"{'family':<28}{'with n':>7}{'mastered':>10}{'kept_all':>10}{'without n':>11}{'mastered':>10}{'kept_all':>10}")
    for fam in fams:
        w = [r for r in R if fam in r["families"]]; wo = [r for r in R if fam not in r["families"]]
        f = lambda L, k=None: sum(rate(r, k or (lambda x: x["mastered"])) for r in L) / max(len(L), 1)
        print(f"{fam:<28}{len(w):>7}{f(w):>10.3f}{f(w, kept_all):>10.3f}{len(wo):>11}{f(wo):>10.3f}{f(wo, kept_all):>10.3f}")
    g = [r for r in R if any(x in GROW for x in r["families"])]
    print("among strategies with a grow family: n =", len(g))
    for fam in fams:
        if fam in GROW: continue
        w = [r for r in g if fam in r["families"]]; wo = [r for r in g if fam not in r["families"]]
        f = lambda L, k=None: sum(rate(r, k or (lambda x: x["mastered"])) for r in L) / max(len(L), 1)
        print(f"  {fam:<28} with: n={len(w):>4} mastered {f(w):.3f} kept_all {f(w, kept_all):.3f}   without: n={len(wo):>4} mastered {f(wo):.3f} kept_all {f(wo, kept_all):.3f}")
    # the kept_all strategies found: those with the best kept-all rate and cheapest passes
    best = sorted((r for r in R if rate(r, kept_all) == 1.0), key=lambda r: sum(x["passes"] for x in r["runs"]))
    print("strategies with all three kept on 3 of 3 seeds:", len(best), "; by cheapest first:")
    for r in best[:8]:
        print("   ", r["families"], r["header"], "passes", [x["passes"] for x in r["runs"]])
    if record:
        res = {"arms": {a: {"kept_all": [], "mastered": []} for a in ("grow_and_freeze_old", "grow_without_freeze_old")}}
        for r in R:
            a = arm_of(r["families"])
            if a:
                res["arms"][a]["kept_all"].append(rate(r, kept_all)); res["arms"][a]["mastered"].append(rate(r))
        j = protocol.judge(PRED, res)
        print("verdict:", j["verdict"], {a: (len(v["mastered"]), sum(v["kept_all"]) / max(len(v["kept_all"]), 1)) for a, v in res["arms"].items()})
        protocol.report(EXPERIMENT_ID, res, notes="Per-strategy detail: growing_networks/work/language/l004_runs.jsonl")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register": register()
    elif cmd == "run": run()
    elif cmd == "report": report(len(sys.argv) > 2 and sys.argv[2] == "record")
