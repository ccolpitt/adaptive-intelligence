import sys, time, numpy as np
from share import *
arms = sys.argv[1].split(",")
seeds = range(int(sys.argv[2]), int(sys.argv[3]))
for arm in arms:
    t0=time.time(); rr=[run_sequence(arm,s)[0] for s in seeds]
    f=lambda k: np.mean([r[k] for r in rr])
    print(f"{arm:14s} mastered {f('mastered_each'):.2f} kept {f('kept_mean'):.3f} min {min(r['kept_min'] for r in rr):.2f} allkept {f('all_kept'):.2f} hid {f('hidden'):.2f} conn {f('connections'):.1f} nz {f('conn_nonzero'):.1f} ex {np.median([r['examples'] for r in rr]):.0f} extra {f('extra'):.1f}  {time.time()-t0:.0f}s", flush=True)
