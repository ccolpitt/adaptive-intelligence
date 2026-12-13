import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(H + "/sq.py").read()
s = s.replace('''    net, r0 = run_plain(t, h, kind, seed, wd=wd, cap=cap)
    if not r0["fit"]:
        return net, dict(r0, before_work=r0["work"], before_held=r0["held"])
    keep = lambda:''', '''    net, r0 = run_plain(t, h, kind, seed, wd=wd, cap=cap)
    if not r0["fit"]:
        return net, dict(r0, before_work=r0["work"], before_held=r0["held"])
    prune_net(net, t, ft)
    return net, result(net, t, 1, dict(before_work=r0["work"], before_held=r0["held"], before_stored=r0["stored"]))


def prune_net(net, t, ft=100):
    keep = lambda:''')
s = s.replace('''                break
    return net, result(net, t, 1, dict(before_work=r0["work"], before_held=r0["held"], before_stored=r0["stored"]))


def grown_net''', '''                break
    return net


def grown_net''')
open(H + "/sq.py", "w").write(s)

e = open(H + "/exp.py").read()
e = e.replace('''        net, r = run_grow(t, c["kind"], seed, cap=8000 if c["task"] == "sumdiff" else 4000, maxh=40 if c["kind"] != "softmax" else 8)''', '''        net, r = run_grow(t, c["kind"], seed, wd=c.get("wd", 0.0), cap=8000 if c["task"] == "sumdiff" else 4000, maxh=40 if c["kind"] != "softmax" else 8)
    elif m == "growprune":
        net, r = run_grow(t, c["kind"], seed, wd=c.get("wd", 0.0), cap=8000 if c["task"] == "sumdiff" else 4000, maxh=40)
        if r["fit"]:
            r0 = dict(r); prune_net(net, t); r = result(net, t, r0["steps"], dict(before_work=r0["work"], before_held=r0["held"], total_steps=r0["total_steps"]))''')
e = e.replace('''EXPS = {"sq005": cells_sq005,''', '''def cells_sq006():
    out = []
    for task in LARGE:
        out += [dict(task=task, kind="add", h=1, method="grow", arm="grow"),
                dict(task=task, kind="add", h=1, method="grow", wd=0.01, arm="grow_wd"),
                dict(task=task, kind="add", h=1, method="growprune", wd=0.01, arm="grow_wd_prune"),
                dict(task=task, kind="add", h=LARGE[task], method="plain", arm="plain_L")]
    return out


def cells_sq007():
    return [dict(task="sumdiff", kind="add", h=20, method="long", wd=wd, arm=f"h20_wd{wd}") for wd in (0.01, 0.03)]


EXPS = {"sq006": cells_sq006, "sq007": cells_sq007, "sq005": cells_sq005,''')
e = e.replace('AFTER = [0, 1000, 3000, 10000]', 'AFTER = [0, 1000, 3000, 10000]\nAFTER7 = [0, 3000, 10000, 40000]')
e = e.replace('''        s, _, rec = train(net, t, 20000, wd=c["wd"], after=AFTER)''', '''        s, _, rec = train(net, t, 20000 if exp_name[0] != "sq007" else 60000, wd=c["wd"], after=AFTER if exp_name[0] != "sq007" else AFTER7)''')
e = e.replace('def arm_of(c):', 'exp_name = [""]\n\n\ndef arm_of(c):')
e = e.replace('''    res = run(a.exp, a.seeds, outfile)''', '''    exp_name[0] = a.exp
    res = run(a.exp, a.seeds, outfile)''')
e = e.replace('''        if exp == "sq004":
            for kk in AFTER:''', '''        if exp in ("sq004", "sq007"):
            for kk in (AFTER if exp == "sq004" else AFTER7):''')
e = e.replace('''            g = (r["rec"].get("10000") - r["rec"].get("0")) if r["fit"] and "10000" in r["rec"] else 0.0
            a.setdefault(f"gain10000:{task}", []).append(g)''', '''            g = (r["rec"].get("10000") - r["rec"].get("0")) if r["fit"] and "10000" in r["rec"] else 0.0
            a.setdefault(f"gain10000:{task}", []).append(g)
            g4 = (r["rec"].get("40000") - r["rec"].get("0")) if r["fit"] and "40000" in r["rec"] else 0.0
            a.setdefault(f"gain40000:{task}", []).append(g4)''')
e = e.replace('if bl and exp != "sq004":', 'if bl and exp not in ("sq004", "sq007"):')
open(H + "/exp.py", "w").write(e)
print("patched")
