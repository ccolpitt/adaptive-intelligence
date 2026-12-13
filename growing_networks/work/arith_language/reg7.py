"""Register / report helpers (thin wrapper on swarm/protocol.py) for agent `language`, round 7."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol
sys.path.insert(0, str(Path(__file__).parent))

COMPONENTS = ["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]
REP = "symbols at fixed positions, learned vector per symbol (see lang.py)"


def register(exp_id, question, hypothesis, prediction, arms, tasks, seeds, budget, command, script, dry=False, follows=None):
    if dry:
        return
    protocol.register(dict(id=exp_id, agent="language", question=question, hypothesis=hypothesis, prediction=prediction,
                           arms=arms, tasks=tasks, representation=REP, seeds=seeds, budget=budget, command=command,
                           script=script, components=protocol.component_versions(COMPONENTS), follows=follows or []))


def report(exp_id, results, notes, dry=False):
    if dry:
        return None
    e = protocol.report(exp_id, results, notes=notes, agent="language")
    return e["verdict"], e["judge"]


def picks3(min_ok=5):
    """Best (median compute, hidden, lr, weight decay) per design over the no-decay tuning (tune1/tune2) and the decay tuning (tune3)."""
    here = Path(__file__).parent
    t1 = json.load(open(here / "tune1_results.json"))
    t3 = json.load(open(here / "tune3_results.json"))
    out = {}
    for name in t1:
        best = None
        cands = [(k.split(",") + ["0.0"], v) for k, v in t1[name].items()] + [(k.split(","), v) for k, v in t3.get(name, {}).items()]
        for (h, lr, wd), (ok, med, st) in cands:
            if ok >= min_ok and (best is None or med < best[0]):
                best = (med, int(h), float(lr), float(wd))
        out[name] = best
    return out


def picks(path=None, min_ok=4):
    """Best (hidden size, learning rate) per design from the tuning run: least median compute, at least 4 of 5 mastered."""
    path = path or str(Path(__file__).parent / "tune1_results.json")
    t = json.load(open(path))
    out = {}
    for name, res in t.items():
        best = None
        for key, (ok, med, st) in res.items():
            if ok >= min_ok and (best is None or med < best[0]):
                h, lr = key.split(",")
                best = (med, int(h), float(lr))
        out[name] = best
    return out
