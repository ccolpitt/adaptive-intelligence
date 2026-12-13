"""Small helpers shared by my experiment files: append-only rows, resume, and register/report through swarm/protocol.py."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[2]))
from swarm import protocol


def rows(path): return [json.loads(l) for l in Path(path).read_text().splitlines()] if Path(path).exists() else []
def append(path, r):
    with Path(path).open("a") as f: f.write(json.dumps(r) + "\n")
def register(**kw):
    kw.setdefault("agent", "instructions"); kw.setdefault("components", protocol.component_versions([]))
    protocol.register(kw)
def report(eid, prediction, results, notes):
    j = protocol.judge(prediction, results); print(json.dumps(j, indent=1, default=str)); protocol.report(eid, results, notes=notes)
