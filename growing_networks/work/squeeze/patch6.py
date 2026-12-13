import os
H = os.path.dirname(os.path.abspath(__file__))
e = open(H + "/exp.py").read()
e = e.replace('''net, r = run_grow(t, c["kind"], seed, wd=c.get("wd", 0.0), cap=8000 if c["task"] == "sumdiff" else 4000, maxh=40 if c["kind"] != "softmax" else 8)
    elif m == "growprune":''', '''net, r = run_grow(t, c["kind"], seed, wd=c.get("wd", 0.0), window=c.get("window", 200), cap=8000 if c["task"] == "sumdiff" else 4000, maxh=40 if c["kind"] != "softmax" else 8)
    elif m == "growprune":''')
e = e.replace('''EXPS = {"sq006": cells_sq006,''', '''def cells_sq008():
    out = []
    for wd in (0.0, 0.003, 0.01, 0.03, 0.1):
        out.append(dict(task="sumdiff", kind="add", h=1, method="grow", wd=wd, arm=f"grow_wd{wd}"))
    out.append(dict(task="sumdiff", kind="add", h=1, method="grow", wd=0.01, window=500, arm="grow_wd0.01_patient"))
    out.append(dict(task="sumdiff", kind="add", h=1, method="growprune", wd=0.01, arm="grow_wd0.01_prune"))
    out.append(dict(task="sumdiff", kind="add", h=20, method="plain", arm="plain_L"))
    for task in ("compare", "calc"):
        out.append(dict(task=task, kind="add", h=1, method="grow", wd=0.01, arm="grow_wd0.01"))
        out.append(dict(task=task, kind="add", h=LARGE[task], method="plain", arm="plain_L"))
    return out


EXPS = {"sq008": cells_sq008, "sq006": cells_sq006,''')
e = e.replace('a.seeds = list(range(8300, 8310)) if a.exp == "sq005" else', 'a.seeds = list(range(8300, 8310)) if a.exp in ("sq005", "sq008") else')
open(H + "/exp.py", "w").write(e)
r = open(H + "/registry.py").read()
r = r.replace('"sq006": "sq006-grow-with-decay-then-prune",', '"sq008": "sq008-grow-with-decay-new-seeds", "sq006": "sq006-grow-with-decay-then-prune",')
r = r.replace('''def register(exp, seeds=None):''', '''NOTES["sq008"] = "grow_wd<W> = start at 1 neuron, add one when the loss falls under 1% in 200 steps (500 in _patient), decay W on the first-layer weights and symbol vectors, stop at the first fit. Seeds 8300 to 8309, never used before; settings from sq006 (decay 0.01) and the tuning seeds."
SPEC["sq008"] = dict(
    question="Does growing a network from one neuron with weight decay, and stopping at the first size that fits, answer held-back sums on seeds not used before, and how much decay does it need?",
    hypothesis="Yes. On the two seeds of the pilot and the ten seeds of sq006 (decay 0.01) the grown network ended with 3 neurons and answered 0.44 of held-back sums against 0.03 for 20 neurons. This is not a result of one decay value: 0.003, 0.01 and 0.03 each give a mean above 0.2; no decay (as in sq002) and a large decay of 0.1 give less. The same rule gives nothing above the commonest answer on the calculator.",
    prediction={"all": [
        P("heldfit:sumdiff", "grow_wd0.01", ">", 0.25, stat="mean"),
        P("heldfit:sumdiff", "grow_wd0.003", ">", 0.2, stat="mean"),
        P("heldfit:sumdiff", "grow_wd0.03", ">", 0.2, stat="mean"),
        P("heldfit:sumdiff", "grow_wd0.0", "<", 0.2, stat="mean"),
        P("heldfit:sumdiff", "grow_wd0.01", ">", than="plain_L", times=5.0, stat="mean"),
        P("heldfit:calc", "grow_wd0.01", "<", than="base_commonest", times=1.2, stat="mean")]},
    arms={"grow_wd<W>": "grown from one neuron, decay W, stop at first fit", "grow_wd0.01_patient": "wait 500 steps before adding", "grow_wd0.01_prune": "then prune", "plain_L": "large network, plain", "base_commonest": "baseline"},
    tasks=["sumdiff", "compare", "calc"], budget={"lr": 0.03, "caps": "8000 steps sums, 4000 others", "max_neurons": 40})


def register(exp, seeds=None):''')
open(H + "/registry.py", "w").write(r)
print("ok")
