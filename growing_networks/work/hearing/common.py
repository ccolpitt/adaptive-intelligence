"""Shared plumbing: register before running, report once after, or --check on other seeds with nothing written to records."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from swarm import protocol  # noqa: E402

OUT = Path(__file__).resolve().parent / "out"


def cli(default_seeds):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="run only: no registration, no report (use with other seeds and --out)")
    ap.add_argument("--seeds", type=int, nargs="*", default=default_seeds)
    ap.add_argument("--out", default=None)
    return ap.parse_args()


def register(args, rec, script):
    if args.check:
        return
    rec.update(agent="hearing", representation="hearing channel v1 (see swarm/agents/hearing/handoff.md)",
               components=protocol.component_versions(["experiment protocol", "verdict calculator"]),
               script="growing_networks/work/hearing/" + script)
    protocol.register(rec)


def finish(args, eid, results, notes=""):
    out = Path(args.out) if args.out else OUT
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{eid}.results.json").write_text(json.dumps(results, indent=1, default=str))
    if args.check:
        print("CHECK (not recorded):", json.dumps(results, default=str)[:3000])
        return
    reg = protocol.experiments()[eid]["registered"]
    j = protocol.judge(reg["prediction"], results)
    protocol.report(eid, results, notes=notes)
    protocol.post("hearing", "finding", f"{eid}: verdict {j['verdict']}. {notes}", stream="growing networks", refs=[eid])
    print("VERDICT", eid, j["verdict"], json.dumps(j, default=str)[:1500])
