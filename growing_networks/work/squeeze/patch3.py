import os
H = os.path.dirname(os.path.abspath(__file__))
s = open(H + "/sq.py").read()
s = s.replace("""    new = build(t, old.h + 1, kind, seed)
    with torch.no_grad():
""", """    new = build(t, old.h + 1, kind, seed)
    if kind == "softmax":
        with torch.no_grad():
            new.a.Wq[:old.h] = old.a.Wq; new.a.Wk[:old.h] = old.a.Wk; new.a.gamma.copy_(old.a.gamma); new.a.delta.copy_(old.a.delta)
            new.a.Wq[old.h:] *= 0.2; new.a.Wk[old.h:] *= 0.2
        return new
    with torch.no_grad():
""")
open(H + "/sq.py", "w").write(s)
