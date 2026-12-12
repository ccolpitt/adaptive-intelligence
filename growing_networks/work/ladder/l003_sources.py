"""l003: does it matter how many earlier hidden nodes a new hidden node may read?
Deep climb (binary numbers) with the number of sources per new node = 4, 12 (done in l001), 40, and all earlier nodes.
Seeds 200-204 (the first five of l001, so the 12-source and flat arms are the same runs).
Command: taskset -c 3 .venv/bin/python growing_networks/work/ladder/l003_sources.py"""
import json, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lcore
OUT = HERE / "l003_partial.json"
SEEDS = [200, 201, 202, 203, 204]
VARIANTS = {"deep4": 4, "deep40": 40, "deepall": 0}      # 0 = every alive earlier node
done = json.loads(OUT.read_text()) if OUT.exists() else {}
for v, k in VARIANTS.items():
    for s in SEEDS:
        key = f"{v}|{s}"
        if key in done:
            continue
        t = time.time()
        net, rows = lcore.climb("binary", s, deep=True, topk=k)
        done[key] = dict(rows=rows, secs=time.time() - t)
        OUT.write_text(json.dumps(done)); print(key, round(time.time() - t), flush=True)
