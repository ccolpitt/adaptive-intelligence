import os
H = os.path.dirname(os.path.abspath(__file__))
e = open(H + "/exp.py").read()
e = e.replace('window=c.get("window", 200), cap=8000 if c["task"] == "sumdiff" else 4000,', 'window=c.get("window", 200), cap=c.get("cap", 8000 if c["task"] == "sumdiff" else 4000),')
e = e.replace('''EXPS = {"sq008": cells_sq008,''', '''def cells_sq009():
    return [dict(task="sumdiff", kind="add", h=1, method="grow", wd=0.01, window=w, cap=24000, arm=f"grow_w{w}") for w in (100, 200, 500, 1000, 2000)]


EXPS = {"sq009": cells_sq009, "sq008": cells_sq008,''')
e = e.replace('a.exp in ("sq005", "sq008")', 'a.exp in ("sq005", "sq008", "sq009")')
open(H + "/exp.py", "w").write(e)
r = open(H + "/registry.py").read()
r = r.replace('"sq008": "sq008-grow-with-decay-new-seeds",', '"sq009": "sq009-how-patient-to-grow", "sq008": "sq008-grow-with-decay-new-seeds",')
r = r.replace('''def register(exp, seeds=None):''', '''NOTES["sq009"] = "grow_w<W> = grown from one neuron with decay 0.01, add a neuron only when the loss has fallen under 1% over W steps; cap 24000 steps; at most 40 neurons. heldfit -1 when never fit. Seeds 8300 to 8309."
SPEC["sq009"] = dict(
    question="How long should a growing network wait before adding a neuron, when it is grown from one neuron with weight decay and stopped at the first fit?",
    hypothesis="Waiting longer lets the decay act on each size before it is enlarged, so the network that first fits is smaller or has found more of the rule: held-back sums rise with the waiting time (sq008 saw 0.58 and 0.61 at 500 steps against 0.46 and 0.35 at 200, with fits on 5 and 10 of 10), and at 2000 steps the cap of 24000 steps starts to cost fits.",
    prediction={"all": [
        P("heldfit:sumdiff", "grow_w500", ">", than="grow_w200", times=1.1, stat="mean"),
        P("heldfit:sumdiff", "grow_w1000", ">", than="grow_w200", times=1.1, stat="mean"),
        P("heldfit:sumdiff", "grow_w100", "<", than="grow_w500", times=1.0, stat="mean"),
        P("fit:sumdiff", "grow_w2000", "<", 0.95, stat="mean")]},
    arms={"grow_w<W>": "wait W steps of under 1 percent fall before adding"}, tasks=["sumdiff"], budget={"lr": 0.03, "cap": 24000, "decay": 0.01})


def register(exp, seeds=None):''')
open(H + "/registry.py", "w").write(r)
print("ok")
