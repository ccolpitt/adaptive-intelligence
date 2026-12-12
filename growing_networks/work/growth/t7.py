import r3grow
from gr022_cheap_sharing import *
orig = r3grow.learn
def wrapped(net, skills, cols, rng, led, **kw):
    r = orig(net, skills, cols, rng, led, **kw)
    if kw.get("grow") is False:
        x = kw["x"]; Y = kw["Y"]
        out = net.run(x)
        print("rethink cols", cols, "->", r, "wrong per col", [(int(((out[:, c] > 0) != (Y[:, c] > 0)).sum())) for c in cols], "hidden", net.n_hidden,
              "plast0", int((net.plasticity[net.exists] == 0).sum()), "of", net.n_connections)
    return r
r3grow.learn = wrapped
r, net = run_many("freeze_rethink", 4100, n_in=3, n_skills=4, marks=(1, 2, 3, 4), nums=order_for(4100), max_hidden=12, rethink_steps=1500)
