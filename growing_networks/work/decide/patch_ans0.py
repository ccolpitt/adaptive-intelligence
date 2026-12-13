p = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide/dl.py"
s = open(p).read()
old = '                for k in hp["options"]: ats[k] = Frozen(st, tsub, k, hp["n0"], sd, hp)'
new = '                for k in hp["options"]: ats[k] = Frozen(st, tsub, k.rstrip("0"), 0 if k.endswith("0") else hp["n0"], sd, hp)'
assert old in s; s = s.replace(old, new)
old = '            att = Frozen(st, t, mode if mode != "fresh" else False, hp["n0"], sd, hp); w = ats[mode]'
new = '            att = Frozen(st, t, mode.rstrip("0") if mode != "fresh" else False, 0 if mode.endswith("0") else hp["n0"], sd, hp); w = ats[mode]'
assert old in s; s = s.replace(old, new)
open(p, "w").write(s); print("ok")
