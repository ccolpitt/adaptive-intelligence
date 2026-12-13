import sys
from dh import *
from run_main import order_easy_s1
cases = [(a, int(b)) for a, b in (x.split(":") for x in sys.argv[1].split(","))]; seeds = [100, 101, 102]
cfgs = json.loads(sys.argv[2])
base = dict(lr=0.1, n0=16, window=1, stall=0.9, trial=10)
for c in cases:
    T = order_easy_s1(*[c[0], fam(*c)])
    s1 = [separate1(T, s)["compute"] for s in seeds]
    for rule, h in cfgs:
        rs = [learn(T, rule, s, dict(base, **h)) for s in seeds]
        ch = [sum(x["mode"] in ("ans", "all", "ans0") for x in r["stages"][1:]) for r in rs]
        print(c, rule, h, "ratio vs s1", [round(r["compute"] / b, 2) for r, b in zip(rs, s1)], "ok", sum(r["all_ok"] for r in rs), "reuse stages", ch, flush=True)
