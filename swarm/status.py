"""What is the swarm doing right now? Costs nothing to run.

    python swarm/status.py            # the digest
    python swarm/status.py --seal     # (coordinator only) record checksums of protected files

Prints, from the message board and the experiment records:
  - whether the protected files (the scorer and the tasks) are untouched
  - each agent's latest status line and how long ago it was written
  - open questions and blockers
  - findings, newest last
  - every growing-networks experiment with its verdict
  - what is running on the machine

The written summary for the human is swarm/STATUS.md.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from swarm import protocol  # noqa: E402

PROTECTED = ["growing_networks/core/evaluator.py", "growing_networks/core/tasks.py",
             "store/tasks/connect4/evaluations/eval-v1.json", "store/tasks/connect4/task.json"]
SEAL = ROOT / "swarm" / "protected.sha256"


def _sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def seal():
    SEAL.write_text("".join(f"{_sha(p)}  {p}\n" for p in PROTECTED))
    print(f"sealed {len(PROTECTED)} protected files")


def check_seal():
    if not SEAL.exists():
        return ["no seal recorded yet"]
    problems = []
    for line in SEAL.read_text().splitlines():
        digest, path = line.split("  ", 1)
        if not (ROOT / path).exists():
            problems.append(f"MISSING: {path}")
        elif _sha(path) != digest:
            problems.append(f"CHANGED: {path}")
    return problems


def _age(stamp):
    try:
        then = time.mktime(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")) - time.timezone
        mins = int((time.time() - then) / 60)
        return f"{mins} min ago" if mins < 120 else f"{mins // 60} h ago"
    except Exception:
        return "?"


def digest():
    out = []
    problems = check_seal()
    out.append("PROTECTED FILES: " + ("untouched" if not problems else "; ".join(problems)))
    board = protocol.read_board()
    out.append(f"\nMESSAGES ON THE BOARD: {len(board)}")

    out.append("\nAGENTS (latest status or handoff)")
    latest = {}
    for m in board:
        if m.get("kind") in ("status", "handoff"):
            latest[m["agent"]] = m
    for agent, m in sorted(latest.items()):
        out.append(f"  {agent:<14} {_age(m['time']):<12} {m['text'][:220]}")
    if not latest:
        out.append("  (none yet)")

    for kind, title in (("blocker", "BLOCKERS"), ("question", "OPEN QUESTIONS"),
                        ("proposal", "PROPOSALS FOR SHARED PARTS"), ("decision", "DECISIONS")):
        msgs = [m for m in board if m.get("kind") == kind]
        if msgs:
            out.append(f"\n{title}")
            for m in msgs[-12:]:
                out.append(f"  [{m['agent']}, {_age(m['time'])}] {m['text'][:400]}")

    findings = [m for m in board if m.get("kind") == "finding"]
    out.append(f"\nFINDINGS ({len(findings)}, newest last)")
    for m in findings[-25:]:
        out.append(f"  [{m['agent']}, {_age(m['time'])}] {m['text'][:500]}")

    try:
        from swarm import ideas as idea_log
        all_ideas, themes = idea_log.state()
        counts = {}
        for i in all_ideas.values():
            counts[i["status"]] = counts.get(i["status"], 0) + 1
        out.append(f"\nIDEA LOG ({len(all_ideas)} ideas: {counts}; full list: python swarm/ideas.py list)")
        for th in themes:
            out.append(f"  theme: {th['name']}")
        top = [i for i in all_ideas.values() if i["status"] == "open" and i.get("priority") == "high"]
        for i in top[:12]:
            out.append(f"  {i['id']} [high] {i['text'][:200]}")
    except Exception as e:
        out.append(f"\n(could not read the idea log: {e!r})")

    exps = protocol.experiments()
    out.append(f"\nGROWING-NETWORKS EXPERIMENTS ({len(exps)})")
    for exp_id, e in exps.items():
        res = e["result"]
        verdict = res["verdict"] if res else "no result yet"
        out.append(f"  {exp_id:<38} {verdict:<14} [{e['registered']['agent']}] "
                   f"{e['registered']['question'][:110]}")

    try:
        ps = subprocess.run("ps -eo pid,etimes,pcpu,args --sort=-pcpu | grep -E 'python' "
                            "| grep -v -E 'grep|status.py|mcp|kirocrew|kiro' | head -15",
                            shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
        out.append("\nRUNNING ON THE MACHINE (pid, seconds alive, cpu %, command)")
        out.append("  " + (ps.replace("\n", "\n  ")[:2500] if ps else "(no training or experiment process)"))
        load = Path("/proc/loadavg").read_text().split()[0]
        out.append(f"  load: {load} of 16 cores")
    except Exception as e:  # never let the digest fail on a detail
        out.append(f"\n(could not read the process list: {e!r})")
    return "\n".join(out)


if __name__ == "__main__":
    if "--seal" in sys.argv:
        seal()
    else:
        print(digest())
