import sys
from dh import *
from run_main import order_easy_s1
fm, n, s = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); rules = sys.argv[4].split(",")
hp = dict(lr=0.1, n0=16, window=1, stall=0.9); hp.update(json.loads(sys.argv[5]) if len(sys.argv) > 5 else {})
tasks = order_easy_s1(fm, fam(fm, n))
for r in rules:
    res = learn(tasks, r, s, hp)
    print(r, "ok", res["all_ok"], [(x["task"], x["mode"][:4], x["n_read"], x["n_new"], x["steps"], f'{x["compute"]:.1e}') for x in res["stages"]], flush=True)
