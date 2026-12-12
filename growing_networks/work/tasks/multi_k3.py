"""Follow-up to multi_yardstick.py: three shared on/off hidden nodes, each
reading only the inputs (first-layer patterns, up to sign). Exact LP for the
outputs. A hit is an upper bound; a miss is NOT a proof (hidden-to-hidden
wiring is not searched here; the exhaustive 2-hidden search is in
multi_yardstick.py)."""
import itertools, json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from multi_yardstick import *
pool = [p for p in catalogue(pts) if p[0] == -1]       # one of each +/- pair
print("pool", len(pool), flush=True)
out = {}
t0 = time.time()
for s in [("same_ab", "same_bc", "same_ac"), ("same_ab", "same_bc", "parity3"),
          ("same_ab", "same_bc", "same_ac", "parity3")]:
    ys = [SKILLS[k] for k in s]
    hit = None
    for trio in itertools.combinations(pool, 3):
        F = [tuple(p) + tuple(t[i] for t in trio) for i, p in enumerate(pts)]
        if all_separable(F, ys):
            hit = [list(t) for t in trio]
            break
    out["+".join(s)] = {"three_first_layer_hidden_found": hit is not None, "patterns": hit}
    print(s, hit is not None, round(time.time() - t0), flush=True)
json.dump(out, open(HERE / "multi_k3.json", "w"), indent=1)
