"""Quick check of the headline on other seeds. Usage: ms_verify.py 300 301 302 ...   (about 1.5 minutes per seed on one core)
Runs the four separate networks (sizes 12, 44, 56, 64) and the shared sequence (size 44), prints compute ratio and whether all four were right."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ms import *
SZ = {"B1": 12, "B2": 44, "B3": 56, "B4": 64}
rat = []
for s in [int(a) for a in sys.argv[1:]] or [300, 301, 302]:
    sep = [alone(n, SZ[n], s) for n in NAMES]
    sh = teach_sequence(NAMES, 44, s)
    st = sum(r["compute"] for r in sep)
    rat.append(sh["compute"] / st)
    print(f"seed {s}: separate all right {all(r['ok'] for r in sep)} compute {st:.3e}; shared all right {sh['all_ok']} compute {sh['compute']:.3e}; ratio {rat[-1]:.2f}", flush=True)
print("median ratio", np.median(rat), "(below 1 means the milestone holds on these seeds)")
