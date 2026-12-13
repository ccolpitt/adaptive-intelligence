import sys
from dh import *
from run_main import order_easy_s1
cases = [(a, int(b)) for a, b in (x.split(":") for x in sys.argv[1].split(","))]; seeds = [100, 101, 102]
cfgs = json.loads(sys.argv[2])   # list of [rule, hp]
base = dict(lr=0.1, n0=16, window=1, stall=0.9)
T = {c: order_easy_s1(*[c[0], fam(*c)])  for c in cases}
for c in cases:
    s1 = [separate1(T[c], s)["compute"] for s in seeds]
    for rule, h in cfgs:
        rs = [learn(T[c], rule, s, dict(base, **h)) for s in seeds]
        print(c, rule, h, "ratio vs s1", [round(r["compute"]/b, 2) for r, b in zip(rs, s1)], "ok", sum(r["all_ok"] for r in rs), "modes", [x["mode"][:4] for x in rs[0]["stages"]], flush=True)
