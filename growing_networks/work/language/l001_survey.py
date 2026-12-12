"""l001: which rule families does a random strategy need to master 'same'?

A survey of random strategies from grammar.py (single-task frame, up to 3
optional rules), each run on the task 'same' on 3 seeds with a budget of 1000
steps. Results are appended to l001_runs.jsonl one strategy at a time, so a
stopped run resumes where it stopped.

    taskset -c 11 .venv/bin/python growing_networks/work/language/l001_survey.py run     # run (resumable)
    taskset -c 11 .venv/bin/python growing_networks/work/language/l001_survey.py report  # register-free summary + record
"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import representations, tasks
from growing_networks.work.language import gnlang, grammar_v01 as grammar
from swarm import protocol

HERE = Path(__file__).parent
OUT = HERE / "l001_runs.jsonl"
EXPERIMENT_ID = "l001-which-families-matter"
N = 1200
SEEDS = [0, 1, 2]
STEPS = 1000
MAX_RULES = 3
BASE = 10_000


def register():
    prediction = {"all": [
        {"measure": "mastery_rate", "arm": "without_grow_node", "is": "<=", "value": 0.0, "stat": "max"},
        {"measure": "mastery_rate", "arm": "with_grow_node", "is": ">=", "value": 0.15, "stat": "mean"}]}
    protocol.register(dict(
        id=EXPERIMENT_ID, agent="language",
        question="Of the seven rule families in the generator, which does a random strategy need in order to "
                 "master 'same', and how much does each of the others change the odds?",
        hypothesis="'same' needs a hidden node, so no strategy without the grow_node family can master it "
                   "(grow_connection only adds connections between existing nodes). Among strategies with "
                   "grow_node, a clear share (at least 15 in 100) master it inside 1000 steps.",
        prediction=prediction,
        arms={"with_grow_node": "random strategies whose rule list contains the grow_node family",
              "without_grow_node": "random strategies whose rule list does not"},
        tasks=["same@0.1"], representation="signed@0.1", seeds=SEEDS,
        budget={"steps": STEPS, "strategies": N, "max_rules": MAX_RULES},
        command="taskset -c 11 .venv/bin/python growing_networks/work/language/l001_survey.py run; ... report",
        script="growing_networks/work/language/l001_survey.py",
        components=protocol.component_versions(["network", "task ladder", "representation", "evaluator",
                                                "experiment protocol", "verdict calculator"]),
        notes=f"strategies are grammar.draw({BASE}+i, {MAX_RULES}, 'single') for i in 0..{N-1}"))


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
                r = gnlang.run(s, [tasks.SAME], representations.SIGNED, seed, {"steps": STEPS})
                rows.append({k: r[k] for k in ("steps_to_mastery", "mastered", "hidden", "connections")})
            f.write(json.dumps({"i": i, "families": [n for n, _ in s["genome"]["choices"]],
                                "header": s["genome"]["header"], "runs": rows}) + "\n")
            f.flush()


def rows():
    return [json.loads(l) for l in OUT.read_text().splitlines() if l.strip()]


def report(record):
    R = rows()
    fams = [f[0] for f in grammar.FAMILIES]
    def rate(r): return sum(x["mastered"] for x in r["runs"]) / len(r["runs"])
    out = {"strategies": len(R), "overall_rate": sum(rate(r) for r in R) / len(R)}
    print("strategies:", len(R), " overall mastery rate: %.3f" % out["overall_rate"])
    print(f"{'family':<24}{'with: n':>8}{'rate':>8}{'without: n':>12}{'rate':>8}   exactly-1-hidden among masters (with)")
    for fam in fams:
        w = [r for r in R if fam in r["families"]]; wo = [r for r in R if fam not in r["families"]]
        m1 = [x for r in w for x in r["runs"] if x["mastered"]]
        one = (sum(x["hidden"] == 1 for x in m1) / len(m1)) if m1 else float("nan")
        print(f"{fam:<24}{len(w):>8}{sum(map(rate, w))/max(len(w),1):>8.3f}{len(wo):>12}{sum(map(rate, wo))/max(len(wo),1):>8.3f}   {one:.2f}")
    # the best small grammar: header rate and rule counts among strategies containing grow_node
    g = [r for r in R if "grow_node" in r["families"]]
    for k in (1, 2, 3):
        sub = [r for r in g if len(r["families"]) == k]
        print(f"grow_node strategies with {k} rule(s): n={len(sub)} mastery rate {sum(map(rate, sub))/max(len(sub),1):.3f}")
    for rt in grammar.RATES:
        sub = [r for r in g if r["header"][0] == rt]
        print(f"  learning rate {rt}: n={len(sub)} rate {sum(map(rate, sub))/max(len(sub),1):.3f}")
    for sc in grammar.INIT_SCALES:
        sub = [r for r in g if r["header"][1] == sc]
        print(f"  start scale {sc}: n={len(sub)} rate {sum(map(rate, sub))/max(len(sub),1):.3f}")
    if record:
        res = {"arms": {"with_grow_node": {"mastery_rate": [rate(r) for r in R if "grow_node" in r["families"]]},
                        "without_grow_node": {"mastery_rate": [rate(r) for r in R if "grow_node" not in r["families"]]}}}
        j = protocol.judge({"all": [
            {"measure": "mastery_rate", "arm": "without_grow_node", "is": "<=", "value": 0.0, "stat": "max"},
            {"measure": "mastery_rate", "arm": "with_grow_node", "is": ">=", "value": 0.15, "stat": "mean"}]}, res)
        print("verdict:", j["verdict"])
        protocol.report(EXPERIMENT_ID, res, notes="Per-strategy detail: growing_networks/work/language/l001_runs.jsonl")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "register": register()
    elif cmd == "run": run()
    elif cmd == "report": report(len(sys.argv) > 2 and sys.argv[2] == "record")
