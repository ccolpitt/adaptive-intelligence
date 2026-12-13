import sys
from dh import *
fm, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows = jload(CACHE / f"rows_main_{fm}_{n}.json")[str(seed)]
tasks = {t["name"]: t for t in fam(fm, n)}
for rule in sys.argv[4].split(","):
    print(rule)
    for st in rows[rule]["stages"]:
        c = s1_cfg(tasks[st["task"]]); r = alone1(tasks[st["task"]], c["N"], seed, c["lr"])
        print(f'  {st["task"]:14s} mode {st["mode"][:5]:5s} new {st["n_new"]:3d} steps {st["steps"]:5d} ok {st["ok"]} compute {st["compute"]:.2e} | s1 N {c["N"]:3d} steps {r["steps"]:4d} compute {r["compute"]:.2e} ratio {st["compute"]/r["compute"]:.2f}')
