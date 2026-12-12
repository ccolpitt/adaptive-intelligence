"""l020: the six optimisers written as strategies agree with torch.optim after 100 steps from the same start.
Two tasks (same: 2 inputs; and_then_or: 3 inputs), seeds 0 to 4 (ten runs per optimiser), signed representation.
    taskset -c 12 .venv/bin/python growing_networks/work/language/l020_optimisers_vs_torch.py register|run|report
"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import tasks
from growing_networks.work.language import optim_check as O
from swarm import protocol

HERE = Path(__file__).parent
EID = "l020-optimisers-vs-torch"
OUT = HERE / "l020_runs.jsonl"
OPTS = ["gradient_descent", "momentum", "rmsprop", "adam", "adamw", "sign_descent"]
TASKS = [tasks.SAME, tasks.AND_THEN_OR]
SEEDS = list(range(100, 105))
PRED = {"all": [{"measure": "max_diff", "arm": o, "is": "<", "value": 1e-9, "stat": "max"} for o in OPTS]}

if __name__ == "__main__":
    c = sys.argv[1]
    if c == "register":
        protocol.register(dict(
            id=EID, agent="language",
            question="Can the language write gradient descent, momentum, RMSProp, Adam, AdamW and sign descent so that they give the same weights as PyTorch?",
            hypothesis="Each optimiser, written as rule state plus one update expression applied to every weight and bias, reaches weights within 1e-9 "
                       "of torch.optim's after 100 steps from identical starting numbers (rounding is about 1e-15, so 1e-9 leaves room for a real mismatch to show).",
            prediction=PRED, arms={o: f"strategies/opt-{o.replace('_','-')}.json against torch.optim ({'a hand-written torch.sign step' if o=='sign_descent' else o})" for o in OPTS},
            tasks=[t.key for t in TASKS], representation="signed", seeds=SEEDS, budget={"steps": 100},
            command="OMP_NUM_THREADS=1 PYTHONPATH=. taskset -c 12 .venv/bin/python growing_networks/work/language/l020_optimisers_vs_torch.py run",
            script="growing_networks/work/language/l020_optimisers_vs_torch.py",
            components=protocol.component_versions(["network", "task ladder", "representation", "experiment protocol", "verdict calculator"]),
            notes="Loss is half squared error (the interpreter's), not cross-entropy: the check is of the update rules, which do not depend on the loss. Pilot: seed 0 on 'same', all six within 3.1e-15."))
    elif c == "run":
        with open(OUT, "w") as f:
            for o in OPTS:
                for t in TASKS:
                    for s in SEEDS:
                        r = O.compare(o, t, s)
                        f.write(json.dumps(dict(arm=o, task=t.name, seed=s, **r)) + "\n")
    elif c == "report":
        rows = [json.loads(l) for l in OUT.read_text().splitlines()]
        res = {"arms": {o: {"max_diff": [r["max_diff"] for r in rows if r["arm"] == o], "moved": [r["moved"] for r in rows if r["arm"] == o]} for o in OPTS}}
        print(protocol.report(EID, res, agent="language", notes="ten runs per optimiser (2 tasks x 5 seeds)")["verdict"])
        for o in OPTS:
            print(o, max(res["arms"][o]["max_diff"]), min(res["arms"][o]["moved"]))
