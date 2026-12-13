import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/world")
import w001_codes as w
for seed in (100,101,102):
    print(seed, w.run_one(seed), flush=True)
