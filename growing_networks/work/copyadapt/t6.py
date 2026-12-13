from ccopy import *
tasks = fam("nested", 4)
for v in ["related","frozenrel"]:
    r = learn_copy(tasks, v, 100, dict(lr_copy=0.01, lr_fresh_copy=0.01, n0_copy=16, window_copy=1, max_steps=1500), frac=0.5)
    for s in r["stages"]: print(v, s["task"], s["steps"], "new", s.get("n_new"), "rows", s.get("n_copy_rows"), "rel", s.get("related"), "%.2e"%s["compute"], "per step %.2e"%(s["compute"]/s["steps"]))
