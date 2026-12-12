"""Coordinator's sanity check of the ladder table (2026-12-12).

Question from the person: in the ladder climb, "add" needed 1 new hidden node
where a fresh network needs 3. Is that real reuse of earlier nodes, or a
quirk of the table?

What this does. It re-runs the climb from "copy" up to "B1" with the `tasks`
agent's own code (r3_climb.py, unchanged), then for each task asks:

  * how many hidden nodes existed before the task, and how many it added;
  * what share of the task's questions are still answered correctly when
    the task's answer nodes are cut off from the OLD hidden nodes (those
    added for earlier tasks);
  * the same when they are cut off from the task's OWN new hidden nodes.

If cutting off the old nodes breaks the task, the task really uses them.

Run:  python growing_networks/work/coordinator/reuse_check.py
This is a check, not a registered experiment. The registered version is the
`ladder` agent's job in round four (idea i100).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tasks"))
import r3_climb  # noqa: E402

UNTIL = "B1"
out = {}
for rep in ("onehot", "binary", "magnitude"):
    for seed in (10, 11, 12):
        net, rows = r3_climb.climb(rep, seed, until=UNTIL)
        earlier = set()
        for row in rows:
            rung = row["rung"]
            s, e = net.heads[rung]
            own = np.array([r == rung for r in net.rung_of_hidden], bool)
            # hidden nodes that existed when this task was taught, and are not its own
            old = np.array([r in earlier for r in net.rung_of_hidden], bool)
            ok_all = float(net.rung_ok(rung).mean())
            keep = net.Who.copy()

            def share_without(mask):
                net.Who = keep.copy()
                net.Who[mask, s:e] = 0.0
                v = float(net.rung_ok(rung).mean())
                net.Who = keep
                return v

            # how strongly the task's answer nodes are wired to old and to own nodes
            w_old = float(np.abs(keep[old, s:e]).sum()) if old.any() else 0.0
            w_own = float(np.abs(keep[own, s:e]).sum()) if own.any() else 0.0
            out.setdefault(rep, {}).setdefault(rung, []).append(dict(
                seed=seed, old_nodes=int(old.sum()), new_nodes=int(own.sum()), right=ok_all,
                right_without_old=share_without(old) if old.any() else None,
                right_without_own=share_without(own) if own.any() else None,
                strength_to_old=round(w_old, 2), strength_to_own=round(w_own, 2)))
            earlier.add(rung)
        print(rep, seed, "done", flush=True)

(HERE / "reuse_check.json").write_text(json.dumps(out, indent=1))


def med(vals):
    vals = [v for v in vals if v is not None]
    return None if not vals else float(np.median(vals))


for rep, tasks_ in out.items():
    print(f"\n{rep}: task | old nodes | new nodes | right | right with old nodes cut | right with own nodes cut")
    for rung, runs in tasks_.items():
        f = lambda k: med([r[k] for r in runs])  # noqa: E731
        fmt = lambda v: "  -  " if v is None else f"{v:5.2f}"  # noqa: E731
        print(f"  {rung:<10} {f('old_nodes'):>4.0f} {f('new_nodes'):>4.0f}   {fmt(f('right'))}   {fmt(f('right_without_old'))}   {fmt(f('right_without_own'))}")
