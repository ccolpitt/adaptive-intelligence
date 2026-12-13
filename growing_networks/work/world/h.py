"""Shared harness for the world experiments: register before running, run seed by seed (resumable), report once.

Usage of every experiment script:
    python <script>                     register, run the registered seeds, write the result, report
    python <script> --seeds 20 21 22 --dry [--out file.json]
                                         run other seeds, print the table and the verdict, register and write nothing registered
"""
from __future__ import annotations
import argparse, json, os, sys, time, math
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, ROOT); sys.path.insert(0, HERE)
from swarm import protocol  # noqa: E402

AGENT = "world"


def main(exp, run_one, table, seeds_default=tuple(range(10))):
    exps = exp if isinstance(exp, list) else [exp]
    exp = exps[0]
    """exp: dict for protocol.register (id, question, hypothesis, prediction, arms, tasks, representation, budget, source, notes).
    run_one(seed) -> {arm: {measure: value}}.  table(results) prints a summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    seeds = list(args.seeds) if args.seeds else list(seeds_default)
    script = os.path.relpath(sys.argv[0], ROOT) if os.path.isabs(sys.argv[0]) else sys.argv[0]
    script = "growing_networks/work/world/" + os.path.basename(sys.argv[0])
    dry = args.dry or args.seeds is not None
    partial = os.path.join(HERE, f"{exp['id']}_partial.json") if not dry else (args.out or os.path.join(os.environ.get("KIROCREW_SCRATCH", "/tmp"), f"{exp['id']}_dry.json"))
    if not dry:
        for e in exps:
            rec = dict(e); rec.update(agent=AGENT, seeds=seeds, command=f"python {script}", script=script,
                                      components=protocol.component_versions(["network", "experiment protocol", "verdict calculator"]))
            if not any(r.get("id") == e["id"] and r.get("type") == "registered" for r in protocol._read(protocol.RECORDS)):
                protocol.register(rec)
    done = {}
    if os.path.exists(partial):
        done = json.load(open(partial))
    t0 = time.time()
    for s in seeds:
        if str(s) in done: continue
        done[str(s)] = run_one(s)
        json.dump(done, open(partial, "w"))
        print(f"seed {s} done at {time.time() - t0:.0f}s", flush=True)
    arms = {}
    for s in seeds:
        for arm, ms in done[str(s)].items():
            for m, v in ms.items():
                arms.setdefault(arm, {}).setdefault(m, []).append(v)
    results = {"arms": arms, "seeds": seeds}
    table(results)
    for e in exps:
        judged = protocol.judge(e["prediction"], results)
        print("\nverdict", e["id"], ":", judged["verdict"])
        for p in judged.get("parts", []):
            print("  ", p["verdict"], p.get("left"), p.get("right"))
        if not dry:
            json.dump(results, open(os.path.join(HERE, f"{e['id']}_results.json"), "w"))
            protocol.report(e["id"], results, notes=e.get("notes", ""))
            protocol.post(AGENT, "finding", f"{e['id']}: verdict {judged['verdict']}. See growing_networks/records/experiments.jsonl and swarm/agents/world/handoff.md.",
                          stream="growing networks", refs=[e["id"]])


def med(a):
    a = sorted(float("inf") if x is None else x for x in a)
    return a[len(a) // 2] if len(a) % 2 else (a[len(a) // 2 - 1] + a[len(a) // 2]) / 2
