"""tune.py: choose init_old (scale of the starting weights on old features) on calibration seeds 13290-13292 and 12 links. 20261216"""
import sys, os, json, numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "stepping"))
import call, links
L = links.build(os.path.join(HERE, "..", "stepping", "cal_all.json"))
want = "n_equal,count4,count5,abs_diff,max4,three_steps,any_row_full,echo,and4,add4,equal3,parity4,within_one".split(",")
L = [l for l in L if l["child"] in want and (l["parent"], l["child"]) not in (("P1", "three_steps"), ("and", "equal3"))]
res = {}
for io in [float(x) for x in sys.argv[1].split(",")]:
    hp = dict(call.HP, init_old=io); rb, rc = [], []
    for lk in L:
        chain = lk["chain"] or [lk["parent"]]; order = chain + [lk["c"], lk["child"]] + call.L_TASKS
        for sd in (13290, 13291, 13292):
            a = call.life(lk["child"], [], sd, order, hp=hp, later=None)["E"]
            if a < 10 * 1: pass
            b = call.life(lk["child"], [lk["parent"]], sd, order, hp=hp, later=None)["E"]
            c = call.life(lk["child"], [lk["c"]], sd, order, hp=hp, later=None)["E"]
            rb.append(b / max(a, 1)); rc.append(c / max(a, 1))
    print("init_old", io, "median B/A %.2f  C/A %.2f  geomean B/A %.2f C/A %.2f  share B<C %.2f" % (np.median(rb), np.median(rc), np.exp(np.mean(np.log(rb))), np.exp(np.mean(np.log(rc))), np.mean(np.array(rb) < np.array(rc))), flush=True)
