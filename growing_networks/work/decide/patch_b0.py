p = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide/dl.py"
s = open(p).read()
old = "    hp = dict(HP, **(hp or {})); st = State(); byn"
new = '''    hp = dict(HP, **(hp or {}))
    if rule == "b0": rule = "bcap"; hp["options"] = ("ans0",)      # b0: trial between fresh neurons and a cheap read of old answer neurons
    st = State(); byn'''
assert old in s; s = s.replace(old, new); open(p, "w").write(s); print("ok")
