"""Register / report helpers for agent `stream`, round 8 (thin wrapper on swarm/protocol.py)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol
sys.path.insert(0, str(Path(__file__).parent))
COMPONENTS = ["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]
REP = "symbols read one at a time, learned vector per symbol, delayed connections (private code sl8.py)"


def register(exp_id, question, hypothesis, prediction, arms, tasks, seeds, budget, command, script, dry=False, follows=None):
    if dry:
        return
    protocol.register(dict(id=exp_id, agent="stream", question=question, hypothesis=hypothesis, prediction=prediction,
                           arms=arms, tasks=tasks, representation=REP, seeds=seeds, budget=budget, command=command,
                           script=script, components=protocol.component_versions(COMPONENTS), follows=follows or []))


def report(exp_id, results, notes, dry=False):
    if dry:
        return None
    e = protocol.report(exp_id, results, notes=notes, agent="stream")
    return e["verdict"], e["judge"]
