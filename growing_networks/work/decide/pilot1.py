import sys
from dh import *
famname, n = sys.argv[1], int(sys.argv[2]); seeds = [int(s) for s in sys.argv[3].split(",")]; rules = sys.argv[4].split(",")
hp = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
tasks = order_easy(famname, fam(famname, n)); print([t["name"] for t in tasks])
for s in seeds:
    sp = separate(famname, tasks, s); line = f"seed {s} sep {sp['compute']:.2e} ok={sp['ok']} |"
    for r in rules:
        t0 = time.time(); res = learn(tasks, r, s, hp)
        line += f" {r}: {res['compute']/sp['compute']:.2f}{'' if res['all_ok'] else '(FAIL)'} nc {res['compute_nc']/sp['compute']:.2f} [{time.time()-t0:.0f}s] |"
        print("    ", r, [(x['mode'][:5], x['n_read'], x['n_new']) for x in res['stages']], flush=True)
    print(line, flush=True)
