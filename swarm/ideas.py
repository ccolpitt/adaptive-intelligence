"""The idea log: every idea worth testing, in one place.

This file is the "idea log" component (see components.json).

Findings go on the message board and tested ideas go in the experiment
record. This log holds what has NOT been tested yet, so that ideas are not
lost in handoff notes, are not tested twice, and can be ranked.

    python swarm/ideas.py add --agent NAME --stream "growing networks" \
        --text "one plain sentence: what to try and what we expect" \
        --source "the finding, experiment id or person it came from" \
        --cost small|medium|large --theme "optional theme name"
    python swarm/ideas.py list                 # open ideas
    python swarm/ideas.py list --all           # every idea with its status
    python swarm/ideas.py claim --id i007 --agent NAME
    python swarm/ideas.py done  --id i007 --experiment g012-some-name
    python swarm/ideas.py drop  --id i007 --why "duplicate of i003"
    python swarm/ideas.py theme --name "..." --text "..." --agent NAME

Grooming is the coordinator's job, not an agent's:
    python swarm/ideas.py merge --id i012 --into i003     # i012 says the same as i003
    python swarm/ideas.py rank  --id i003 --priority high|medium|low

Nobody is obliged to add an idea. But an idea that is written down anywhere
is written down HERE, so that there is one place to look.

An idea is small enough to become one experiment. A theme is a direction that
many ideas belong to. Nothing is ever deleted: the file is append-only and
the current state of an idea is worked out from its history.

Cost is a guess at compute plus agent time: small (minutes), medium (an hour
or two), large (many hours).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import sys
import time
from pathlib import Path

VERSION = "0.1"
ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "swarm" / "ideas.jsonl"
COSTS = ("small", "medium", "large")


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _rows():
    if not LOG.exists():
        return []
    return [json.loads(line) for line in LOG.read_text().splitlines() if line.strip()]


def _append(make_row):
    """Add one row. The id is chosen while the file is locked, so two agents
    adding at the same moment cannot get the same id."""
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        rows = [json.loads(line) for line in f.read().splitlines() if line.strip()]
        row = make_row(rows)
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)
    return row


def add(agent, text, stream="", source="", cost="medium", theme=""):
    if cost not in COSTS:
        raise ValueError(f"cost must be one of {COSTS}")

    def make(rows):
        n = sum(1 for r in rows if r["event"] == "added") + 1
        return {"event": "added", "id": f"i{n:03d}", "time": _now(), "agent": agent,
                "stream": stream, "text": text, "source": source, "cost": cost, "theme": theme}
    return _append(make)


def theme(agent, name, text):
    return _append(lambda rows: {"event": "theme", "time": _now(), "agent": agent,
                                 "name": name, "text": text})


def _change(event, idea_id, **more):
    def make(rows):
        if not any(r["event"] == "added" and r["id"] == idea_id for r in rows):
            raise ValueError(f"no idea with id {idea_id}")
        return {"event": event, "id": idea_id, "time": _now(), **more}
    return _append(make)


def claim(idea_id, agent):
    return _change("claimed", idea_id, agent=agent)


def done(idea_id, experiment):
    return _change("tested", idea_id, experiment=experiment)


def drop(idea_id, why):
    return _change("dropped", idea_id, why=why)


def merge(idea_id, into):
    return _change("merged", idea_id, into=into)


def rank(idea_id, priority):
    if priority not in ("high", "medium", "low"):
        raise ValueError("priority must be high, medium or low")
    return _change("ranked", idea_id, priority=priority)


def state():
    """Every idea with its current status: open, claimed, tested or dropped."""
    ideas, themes = {}, []
    for r in _rows():
        if r["event"] == "added":
            ideas[r["id"]] = {**r, "status": "open"}
        elif r["event"] == "theme":
            themes.append(r)
        elif r["id"] in ideas and r["event"] == "ranked":
            ideas[r["id"]]["priority"] = r["priority"]
        elif r["id"] in ideas:
            ideas[r["id"]]["status"] = r["event"]
            ideas[r["id"]].update({k: v for k, v in r.items() if k not in ("event", "id", "time")})
    return ideas, themes


def main(argv=None):
    p = argparse.ArgumentParser(description="The idea log")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("--agent", required=True)
    a.add_argument("--text", required=True)
    a.add_argument("--stream", default="")
    a.add_argument("--source", default="")
    a.add_argument("--cost", default="medium", choices=COSTS)
    a.add_argument("--theme", default="")
    t = sub.add_parser("theme")
    t.add_argument("--agent", required=True)
    t.add_argument("--name", required=True)
    t.add_argument("--text", required=True)
    c = sub.add_parser("claim")
    c.add_argument("--id", required=True)
    c.add_argument("--agent", required=True)
    d = sub.add_parser("done")
    d.add_argument("--id", required=True)
    d.add_argument("--experiment", required=True)
    x = sub.add_parser("drop")
    x.add_argument("--id", required=True)
    x.add_argument("--why", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--id", required=True)
    m.add_argument("--into", required=True)
    rk = sub.add_parser("rank")
    rk.add_argument("--id", required=True)
    rk.add_argument("--priority", required=True, choices=("high", "medium", "low"))
    ls = sub.add_parser("list")
    ls.add_argument("--all", action="store_true")
    ls.add_argument("--stream", default="")
    args = p.parse_args(argv)
    if args.cmd == "add":
        print("added", add(args.agent, args.text, args.stream, args.source, args.cost, args.theme)["id"])
    elif args.cmd == "theme":
        theme(args.agent, args.name, args.text)
        print("theme recorded")
    elif args.cmd == "claim":
        claim(args.id, args.agent)
        print("claimed")
    elif args.cmd == "done":
        done(args.id, args.experiment)
        print("marked tested")
    elif args.cmd == "drop":
        drop(args.id, args.why)
        print("dropped")
    elif args.cmd == "merge":
        merge(args.id, args.into)
        print("merged")
    elif args.cmd == "rank":
        rank(args.id, args.priority)
        print("ranked")
    else:
        ideas, themes = state()
        if themes:
            print("THEMES")
            for th in themes:
                print(f"  {th['name']}: {th['text']}")
            print()
        counts = {}
        for i in ideas.values():
            counts[i["status"]] = counts.get(i["status"], 0) + 1
        print("IDEAS", counts)
        order = {"high": 0, "medium": 1, "low": 2}
        for i in sorted(ideas.values(), key=lambda i: (order.get(i.get("priority"), 1), i["id"])):
            if not args.all and i["status"] != "open":
                continue
            if args.stream and args.stream not in i["stream"]:
                continue
            tag = f" <{i['theme']}>" if i.get("theme") else ""
            pr = f"{i['priority']} priority, " if i.get("priority") else ""
            print(f"  {i['id']} [{pr}{i['status']}, {i['cost']}, {i['stream'] or 'both'}]{tag} "
                  f"{i['text']}  (from: {i['source'] or '?'})")


if __name__ == "__main__":
    sys.exit(main())
