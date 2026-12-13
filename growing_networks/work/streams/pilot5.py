import time
import stm
for tasks, nm in [([("add", 4)], "add"), (stm.TASKS4, "all")]:
    for kind in ("fixed", "stream"):
        for seed in (100, 101):
            t = time.time()
            r = stm.min_size(kind, tasks, seed)
            print(nm, kind, seed, r, round(time.time() - t, 1), flush=True)
