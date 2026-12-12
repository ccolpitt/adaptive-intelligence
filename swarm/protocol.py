"""The shared protocol: how agents talk to each other and record experiments.

This file is the "experiment protocol" and "message board" components (see
components.json). Read swarm/README.md for the rules in plain words.

Three things live here.

1. The message board. One append-only file every agent can write to and read.
       python swarm/protocol.py post --agent NAME --kind finding --text "..."
       python swarm/protocol.py read --last 30

2. The experiment record. An experiment is written down BEFORE it runs
   (register) and its outcome is written once AFTER (report). Records are
   never edited. A record states its prediction in a form a program can
   check, so the verdict is computed, not argued.

3. The verdict calculator (judge). Given a prediction and the numbers that
   came back, it answers supported, refuted or inconclusive.

Everything is plain JSON, one record per line, so any agent or person can
read it with no special tool.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

VERSION = "0.2"

ROOT = Path(__file__).resolve().parent.parent
BOARD = ROOT / "swarm" / "board.jsonl"
RECORDS = ROOT / "growing_networks" / "records" / "experiments.jsonl"
COMPONENTS = ROOT / "components.json"

KINDS = ("status", "finding", "question", "proposal", "blocker", "claim", "handoff", "decision")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _append(path, obj):
    """Add one line to a shared file. The lock means two agents writing at
    the same moment cannot corrupt each other's lines."""
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(obj, sort_keys=True, default=str) + "\n"
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(line)
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def _read(path):
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"kind": "unreadable", "text": line})
    return out


def git_commit(root=ROOT):
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def component_versions(names=None):
    """The current version of each named component, read from components.json."""
    comps = json.loads(COMPONENTS.read_text())["components"]
    return {n: c["version"] for n, c in comps.items() if names is None or n in names}


# ------------------------------------------------------------ message board
def post(agent, kind, text, stream="", refs=None):
    """Put a message on the board.

    kind is one of: status (where I am), finding (something measured),
    question (I need an answer), proposal (a change to something shared),
    blocker (I am stuck), claim (I am taking this piece of work, so nobody
    else should), handoff (what the next agent needs), decision (the
    coordinator or the human has ruled).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    msg = {"time": _now(), "agent": agent, "kind": kind, "stream": stream,
           "text": text, "refs": refs or []}
    _append(BOARD, msg)
    return msg


def read_board(last=None, kind=None, agent=None):
    msgs = _read(BOARD)
    if kind:
        msgs = [m for m in msgs if m.get("kind") == kind]
    if agent:
        msgs = [m for m in msgs if m.get("agent") == agent]
    return msgs[-last:] if last else msgs


# -------------------------------------------------------- experiment record
REQUIRED = ("id", "agent", "question", "hypothesis", "prediction", "arms",
            "tasks", "representation", "seeds", "budget", "command", "components")


def register(record, path=RECORDS):
    """Write an experiment down BEFORE it runs.

    Required fields:
      id              short unique name, e.g. "g003-grow-when-stuck"
      agent           who is running it
      question        the plain-words question this answers
      hypothesis      one or two plain sentences: what we think is true and why
      prediction      a checkable statement; see judge() for the forms
      arms            {arm name: what is different in that arm}; one arm is
                      normally the plain control
      tasks           task keys, in the order they are taught
      representation  representation key
      seeds           the list of random seeds
      budget          what each run may spend (steps, questions shown, nodes)
      command         the exact command that reproduces the run
      components      {component: version} used; component_versions() fills it
    Optional: script (path of the experiment's file, relative to the
    repository; a fingerprint of it is stored so the exact code is pinned
    even before it is committed), follows (ids this builds on), source
    (paper or idea it came from), notes.
    """
    missing = [k for k in REQUIRED if k not in record]
    if missing:
        raise ValueError(f"experiment record is missing: {missing}")
    if any(r.get("id") == record["id"] and r.get("type") == "registered" for r in _read(path)):
        raise ValueError(f"experiment id {record['id']} is already registered")
    entry = {"type": "registered", "time": _now(), "code": git_commit(),
             "protocol": VERSION, **record}
    # Agents do not commit, so the git commit alone does not pin the code that
    # ran. If the record names its script, store a fingerprint of that file.
    script = record.get("script")
    if script and (ROOT / script).is_file():
        import hashlib
        entry["script_sha256"] = hashlib.sha256((ROOT / script).read_bytes()).hexdigest()
    _append(path, entry)
    return entry


def report(exp_id, results, notes="", agent="", path=RECORDS, verdict=None):
    """Write an experiment's outcome, once. The verdict is computed from the
    registered prediction unless one is passed in with a reason in notes."""
    rows = _read(path)
    reg = [r for r in rows if r.get("id") == exp_id and r.get("type") == "registered"]
    if not reg:
        raise ValueError(f"{exp_id} was never registered; register before running")
    if any(r.get("id") == exp_id and r.get("type") == "result" for r in rows):
        raise ValueError(f"{exp_id} already has a result; results are written once")
    computed = judge(reg[0]["prediction"], results)
    entry = {"type": "result", "time": _now(), "code": git_commit(), "id": exp_id,
             "agent": agent or reg[0]["agent"], "results": results,
             "verdict": verdict or computed["verdict"], "judge": computed, "notes": notes}
    _append(path, entry)
    return entry


def experiments(path=RECORDS):
    """Every experiment as {id: {"registered": ..., "result": ... or None}}."""
    out = {}
    for r in _read(path):
        if r.get("type") == "registered":
            out[r["id"]] = {"registered": r, "result": None}
        elif r.get("type") == "result" and r.get("id") in out:
            out[r["id"]]["result"] = r
    return out


# --------------------------------------------------------- verdict calculator
_OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
        ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


def _values(results, arm, measure):
    """The per-seed numbers for one measure in one arm. A missing number
    (None) means "never happened", for example never reached mastery, and
    counts as infinity."""
    raw = results["arms"][arm][measure]
    return [math.inf if v is None else float(v) for v in raw]


def judge(prediction, results, min_seeds=3):
    """Check a prediction against results. No opinion is involved.

    A prediction is a dict, or {"all": [...]} of several that must all hold.

    Against a fixed number:
        {"measure": "steps_to_mastery", "arm": "grow", "is": "<", "value": 5000}
    Against another arm (grow needs fewer than 0.8 times what plain needs):
        {"measure": "steps_to_mastery", "arm": "grow", "is": "<",
         "than_arm": "plain", "times": 0.8}

    The number compared is the median over seeds unless "stat" says "mean",
    "min" or "max". Results look like
        {"arms": {"grow": {"steps_to_mastery": [812, 790, None]}, "plain": {...}}}

    supported     the statement holds
    refuted       it does not
    inconclusive  fewer than `min_seeds` seeds, the measure is missing, or
                  both sides are infinite (neither arm ever got there)
    """
    if "all" in prediction:
        parts = [judge(p, results, min_seeds) for p in prediction["all"]]
        verdicts = {p["verdict"] for p in parts}
        v = ("refuted" if "refuted" in verdicts else
             "inconclusive" if "inconclusive" in verdicts else "supported")
        return {"verdict": v, "parts": parts}
    stat = {"median": statistics.median, "mean": statistics.fmean,
            "min": min, "max": max}[prediction.get("stat", "median")]
    try:
        left = _values(results, prediction["arm"], prediction["measure"])
        if "than_arm" in prediction:
            right_vals = _values(results, prediction["than_arm"], prediction["measure"])
            n = min(len(left), len(right_vals))
            right = stat(right_vals)
            times = prediction.get("times", 1.0)
            # "0.8 times the other arm" only means "smaller" for a measure that
            # cannot be negative. On a negative number it flips the meaning, so
            # refuse to judge instead of returning a verdict that reads wrong.
            if times != 1.0 and right < 0:
                return {"verdict": "inconclusive",
                        "why": "'times' used with a negative measure; state the "
                               "margin as a plain difference instead"}
            right = right * times
        else:
            n = len(left)
            right = float(prediction["value"])
    except (KeyError, TypeError) as e:
        return {"verdict": "inconclusive", "why": f"missing data: {e!r}"}
    if n < min_seeds:
        return {"verdict": "inconclusive", "why": f"only {n} seeds; need {min_seeds}"}
    left_stat = stat(left)
    if math.isinf(left_stat) and math.isinf(right):
        return {"verdict": "inconclusive", "why": "neither side ever got there"}
    holds = _OPS[prediction["is"]](left_stat, right)
    return {"verdict": "supported" if holds else "refuted",
            "left": None if math.isinf(left_stat) else left_stat,
            "right": None if math.isinf(right) else right, "seeds": n}


# ------------------------------------------------------------------- CLI
def main(argv=None):
    p = argparse.ArgumentParser(description="Swarm message board and experiment records")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("post", help="put a message on the board")
    a.add_argument("--agent", required=True)
    a.add_argument("--kind", required=True, choices=KINDS)
    a.add_argument("--text", required=True)
    a.add_argument("--stream", default="")
    a.add_argument("--refs", nargs="*", default=[])
    b = sub.add_parser("read", help="read the board")
    b.add_argument("--last", type=int, default=30)
    b.add_argument("--kind")
    b.add_argument("--agent")
    sub.add_parser("experiments", help="list recorded experiments and verdicts")
    args = p.parse_args(argv)
    if args.cmd == "post":
        post(args.agent, args.kind, args.text, args.stream, args.refs)
        print("posted")
    elif args.cmd == "read":
        for m in read_board(args.last, args.kind, args.agent):
            print(f"[{m.get('time','')}] {m.get('agent','?'):<12} {m.get('kind','?'):<9} {m.get('text','')}")
    elif args.cmd == "experiments":
        for exp_id, e in experiments().items():
            res = e["result"]
            print(f"{exp_id:<40} {(res or {}).get('verdict', 'running or abandoned'):<14} "
                  f"{e['registered']['question']}")


if __name__ == "__main__":
    sys.exit(main())
