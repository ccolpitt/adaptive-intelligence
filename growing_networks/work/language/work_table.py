"""Compute, memory and combined work of the six optimisers over 100 steps on 'same' (seed 0), reference gradient descent."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from growing_networks.core import representations as R, tasks
from growing_networks.work.language import gnlang, work2
rows = {}
for o in ["gradient_descent", "momentum", "rmsprop", "adam", "adamw", "sign_descent"]:
    s = gnlang.load(Path(__file__).parent / "strategies" / f"opt-{o.replace('_', '-')}.json")
    r = gnlang.run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 100})
    rows[o] = (r["compute"], r["memory"]["total"], r["memory"]["rule_state"], r["work"])
c0, m0 = rows["gradient_descent"][:2]
print("optimiser, compute, memory(total), rule state, combined vs gradient descent, old work (connection uses)")
for o, (c, m, rs, w) in rows.items():
    print(f"{o}, {c}, {m}, {rs}, {work2.combined(c, m, c0, m0):.4f}, {w}")
