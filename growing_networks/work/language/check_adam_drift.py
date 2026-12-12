"""How fast do the interpreter's step rule (as data) and fastnet's hand-written Adam drift apart on the 128-hidden bracket
network? Same start (seed 12), compare all strengths after n steps. Unregistered diagnostic."""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "tasks"))
import fastnet, ladder_v1 as L
from t005_ladder_difficulty import Rep
from growing_networks.work.language import gnlang
from growing_networks.work.language import l017_bracket_step_rule_as_data as B
task = L.BRACKETS; rep = Rep(task, "one_hot"); x, y = rep.inputs(task), rep.targets(task)
flat = lambda nd: np.array([c["weight"] for c in sorted(nd["connections"], key=lambda c: (c["from"], c["to"]))] + [n["bias"] for n in nd["nodes"]])
for n in (50, 300, 1000):
    fnet = fastnet.Net(rep.width, [128], task.n_outputs, np.random.default_rng(12), 0.5)
    s = B.strategy(); s["rules"] = [s["rules"][0]]
    run = gnlang.Run(s, [task], rep, 0, {"steps": n, "trace": False})
    run.net = fnet.to_core(); run.born_node = {i: 0 for i in run.net.node_id}
    res = run.go()
    fnet2 = fastnet.Net(rep.width, [128], task.n_outputs, np.random.default_rng(12), 0.5)
    fastnet.train(fnet2, x, y, 0.01, n, opt="adam", check_every=10 ** 9)
    print(n, "max abs difference of all strengths:", float(np.abs(flat(res["network"]) - flat(fnet2.to_core().to_dict())).max()), flush=True)
