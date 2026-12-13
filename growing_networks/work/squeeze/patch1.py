import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(H + "/sq.py").read()
s = s.replace("        if s % check == 0 and done is None:", "        if done is not None and stop and after and not marks:\n            return done, opt, rec\n        if s % check == 0 and done is None:")
open(H + "/sq.py", "w").write(s)
e = open(H + "/exp.py").read()
e = e.replace('train(net, t, 60000, wd=c["wd"], after=AFTER)', 'train(net, t, 20000, wd=c["wd"], after=AFTER)')
e = e.replace('EXPS = {"sq001": cells_sq001,', '''def cells_sq005():
    out = []
    small = {"sumdiff": ("wd", 6), "compare": ("plain", 2), "calc": ("plain", 4), "pointer": ("plain", 4)}
    large = {"sumdiff": ("wd", 20), "compare": ("plain", 40), "calc": ("plain", 32), "pointer": ("plain", 32)}
    for task in LARGE:
        out.append(dict(task=task, kind="add", h=small[task][1], method=small[task][0], arm="small"))
        out.append(dict(task=task, kind="add", h=large[task][1], method=large[task][0], arm="large"))
        out.append(dict(task=task, kind="add", h=LARGE[task], method="plain", arm="plain_L"))
        out.append(dict(task=task, kind="add", h=LARGE[task], method="prune", arm="prune_L"))
    out.append(dict(task="pointer", kind="softmax", h=2, method="plain", arm="softmax_h2"))
    out.append(dict(task="pointer", kind="softmax", h=2, method="wd", arm="softmax_h2_wd"))
    return out


EXPS = {"sq005": cells_sq005, "sq001": cells_sq001,''')
e = e.replace('    for task, kind in (("calc", "prod"), ("pointer", "prod"), ("pointer", "softmax")):', '    out.append(dict(task="calc", kind="add", h=4, method="plain")); out.append(dict(task="pointer", kind="add", h=4, method="plain"))\n    for task, kind in (("calc", "prod"), ("pointer", "prod"), ("pointer", "softmax")):')
open(H + "/exp.py", "w").write(e)
print("ok")
