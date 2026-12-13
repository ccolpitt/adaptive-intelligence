p = "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/decide/dl.py"
s = open(p).read()
assert "bcap" not in s
s = s.replace('if rule in ("b", "fresh_w"): mode = "trial"', 'if rule in ("b", "bcap", "fresh_w"): mode = "trial"')
s = s.replace('if rule == "b" and i > 0:\n                for k in hp["options"]', 'if rule in ("b", "bcap") and i > 0:\n                for k in hp["options"]')
old = '            mode = max(fall, key=fall.get); rec["trial"]'
new = '''            mode = max(fall, key=fall.get)
            if rule == "bcap" and mode != "fresh" and fall[mode] < hp["margin"] * fall["fresh"]: mode = "fresh"      # reuse only when clearly better
            rec["trial"]'''
assert old in s
s = s.replace(old, new)
old2 = '            att._opt(); ok = att.run(hp["max_steps"])\n'
new2 = '''            att._opt()
            if rule == "bcap" and mode != "fresh":                                  # a reuse attempt gets a short budget, then fresh neurons
                ok = att.run(hp["reuse_cap"])
                if not ok:
                    w0 += att.work; w1 += att.work_nc; rec["reuse_abandoned_after"] = att.steps; mode = "fresh(after reuse)"
                    att = Frozen(st, t, False, hp["n0"], sd + 500, hp); ok = att.run(hp["max_steps"])
            else: ok = att.run(hp["max_steps"])
'''
assert old2 in s
s = s.replace(old2, new2, 1)
s = s.replace("options=('ans', 'all'),", "options=('ans', 'all'), margin=1.5, reuse_cap=400,")
open(p, "w").write(s)
print("ok")
