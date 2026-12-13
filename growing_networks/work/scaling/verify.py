"""Quick check on seeds you choose (about 10 seconds a seed). Usage: verify.py SEED...
Prints, for 16 different operations on one network, the ratio to 16 separate networks for: the baseline recipe (claim: about 55), the pooled recipe with own
answer nodes (claim: about 19, below half the baseline), the same grown from 8 neurons (claim: about 13, below the fixed one). Writes nothing in res/."""
import sys
from sc3 import *
seeds = [int(a) for a in sys.argv[1:]] or [900, 901, 902]
byn, cfg, order, sh = fam_setup("c_ops", 16); T = [byn[k] for k in order]; R = {"base": [], "pool": [], "grown": []}
for s in seeds:
    sp = sep_bill_cached("c_ops", 16, s, byn, cfg, order)["compute"]
    a = teach2(T, sh["N"], s, lr=sh["lr"], alone_probe=False); b = teach3(T, sh["N"], s, lr=sh["lr"], pool_q=256, test_k=4, test_frac=0.25)
    c = teach3(T, sh["N"], s, lr=sh["lr"], pool_q=256, test_k=4, test_frac=0.25, grow_from=8)
    for k, r in (("base", a), ("pool", b), ("grown", c)): R[k].append(r["compute"] / sp)
    print(f"seed {s}: baseline {R['base'][-1]:.1f} (right {a['all_ok']}), pooled {R['pool'][-1]:.1f} (right {b['all_ok']}), grown {R['grown'][-1]:.1f} (right {c['all_ok']})", flush=True)
print("medians:", {k: round(float(np.median(v)), 1) for k, v in R.items()})
