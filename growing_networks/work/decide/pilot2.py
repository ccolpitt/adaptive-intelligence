import sys
from dh import *
from run_main import order_easy_s1
famname, n = sys.argv[1], int(sys.argv[2]); seeds = [int(s) for s in sys.argv[3].split(",")]; rules = sys.argv[4].split(",")
hp = dict(lr=0.1, n0=16, window=1, stall=0.9); hp.update(json.loads(sys.argv[5]) if len(sys.argv) > 5 else {})
tasks = order_easy_s1(famname, fam(famname, n)); print([t["name"] for t in tasks], hp)
for s in seeds:
    sp = separate1(tasks, s); line = f"seed {s} s1 {sp['compute']:.2e} ok={sp['ok']} |"
    for r in rules:
        t0 = time.time(); res = learn(tasks, r, s, hp)
        line += f" {r}: {res['compute']/sp['compute']:.2f}{'' if res['all_ok'] else '(FAIL)'} nc {res['compute_nc']/sp['compute']:.2f} [{time.time()-t0:.0f}s] |"
        print("    ", r, [(x['mode'][:4], x['n_read'], x['n_new']) for x in res['stages']], flush=True)
    print(line, flush=True)
