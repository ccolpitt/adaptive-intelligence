"""Side check on the yardstick: can a network with TWO hidden nodes (on/off
hidden nodes) ever use fewer connections than the best network with one?
Runs the two-hidden search for one member of every 3-input class that needs a hidden node
and for the 2-input same/different."""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import yardstick as Y
d = json.load(open(HERE / "smallest_networks.json"))
t0 = time.time()
out = {}
for n, reps in ((2, [6]), (3, [6, 22, 24, 25, 27, 30, 60, 105])):
    for rep in reps:
        y = list(Y.table_of(n, rep))
        b = Y.solve_k2_threshold(n, y)
        one = d["n"][str(n)]["functions"][str(rep)]["connections"]
        out[f"{n}:{rep}"] = {"one_hidden_connections": one, "two_hidden_connections": None if b is None else b[0]}
        print(n, rep, out[f"{n}:{rep}"], round(time.time() - t0), flush=True)
json.dump(out, open(HERE / "check_two_hidden.json", "w"), indent=1)
