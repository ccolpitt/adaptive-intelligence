"""Register and report helpers for the streams experiments (thin wrapper on swarm/protocol.py)."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol

COMPONENTS = ["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]

def register(exp_id, question, hypothesis, prediction, arms, tasks, seeds, budget, command, script, rep, dry=False, follows=None):
    if dry:
        return
    protocol.register(dict(id=exp_id, agent="streams", question=question, hypothesis=hypothesis, prediction=prediction,
                           arms=arms, tasks=tasks, representation=rep, seeds=seeds, budget=budget, command=command,
                           script=script, components=protocol.component_versions(COMPONENTS),
                           follows=follows or []))

def report(exp_id, results, notes, dry=False):
    if dry:
        return None
    e = protocol.report(exp_id, results, notes=notes, agent="streams")
    return e["verdict"], e["judge"]
