import os
H = os.path.dirname(os.path.abspath(__file__))
r = open(H + "/registry.py").read()
r = r.replace('"sq004": "sq004-train-longer", "sq005": "sq005-headline-on-new-seeds"}', '"sq004": "sq004-train-longer", "sq005": "sq005-headline-on-new-seeds",\n      "sq006": "sq006-grow-with-decay-then-prune", "sq007": "sq007-train-much-longer-small-decay"}')
r = r.replace('''    "sq005": "headline cells of sq001 and sq002 repeated on seeds 8300 to 8309, nothing re-tuned.",
}''', '''    "sq005": "headline cells of sq001 and sq002 repeated on seeds 8300 to 8309, nothing re-tuned.",
    "sq006": "grow = start at 1 neuron, add one when the loss falls under 1% in 200 steps, stop at the first fit (cap 8000 steps sums, 4000 others, at most 40 neurons); grow_wd adds decay 0.01; grow_wd_prune then removes connections while a 100-step retrain keeps every training question right. heldfit -1 when never fit.",
    "sq007": "gain40000 = held-back accuracy 40000 steps after the training questions were all right minus held-back accuracy at that moment (0 when never right within 60000 steps). 8 seeds.",
}''')
r = r.replace('''def register(exp, seeds=None):''', '''SPEC["sq006"] = dict(
    question="If a network is grown from nothing with weight decay and stopped at the first size that fits, and then pruned, how do its held-back accuracy and work compare with growing without decay and with the large plain network?",
    hypothesis="Growing from nothing stops at a smaller size than the plain large network, so it keeps more of what small networks answer unseen; decay makes the first fit happen in a smaller network still, so grow_wd answers more held-back sums than grow; pruning after growth removes at least 30 percent of the connections on the pointer task.",
    prediction={"all": [
        P("heldfit:sumdiff", "grow_wd", ">", than="grow", times=1.0),
        P("heldfit:sumdiff", "grow_wd", ">", than="plain_L", times=1.5),
        P("work:pointer", "grow_wd_prune", "<", than="grow_wd", times=0.7),
        P("work:compare", "grow_wd", "<", than="plain_L", times=0.2)]},
    arms={"grow": "start at 1 neuron, add one on a stall, stop at first fit", "grow_wd": "same with decay 0.01", "grow_wd_prune": "grow_wd then remove connections while training questions stay right", "plain_L": "large network, plain"},
    tasks=["sumdiff", "compare", "calc", "pointer"], budget={"lr": 0.03, "caps": "8000 steps sums, 4000 others", "max_neurons": 40})
SPEC["sq007"] = dict(
    question="With a small weight decay, does held-back accuracy on sums keep rising for tens of thousands of steps after every training sum is right (the sq004 run showed 0.04 rising to 0.10 over 10000 steps at decay 0.01)?",
    hypothesis="Yes, slowly: at 20 hidden neurons and decay 0.01 the rise continues and passes 0.10 above the value at the first fit 40000 steps later; decay 0.03 rises less because it removes the connections the sums need before the rest relax.",
    prediction={"all": [
        P("gain40000:sumdiff", "h20_wd0.01", ">", 0.10, stat="mean"),
        P("gain40000:sumdiff", "h20_wd0.01", ">", than="h20_wd0.03", times=1.0, stat="mean")]},
    arms={"h20_wd<W>": "20 hidden neurons, decay W on the first-layer weights and symbol vectors, training continued up to 60000 steps; held-back accuracy read 0, 3000, 10000 and 40000 steps after the first fit"},
    tasks=["sumdiff"], budget={"lr": 0.03, "max_steps": 60000, "checkpoints after fit": [0, 3000, 10000, 40000]})


def register(exp, seeds=None):''')
r = r.replace('seeds=(list(range(8300, 8310)) if exp == "sq005" else SEEDS)', 'seeds=(list(range(8300, 8310)) if exp == "sq005" else list(range(8200, 8208)) if exp == "sq007" else SEEDS)')
open(H + "/registry.py", "w").write(r)
e = open(H + "/exp.py").read()
e = e.replace('a.seeds = list(range(8300, 8310)) if a.exp == "sq005" else SEEDS', 'a.seeds = list(range(8300, 8310)) if a.exp == "sq005" else list(range(8200, 8208)) if a.exp == "sq007" else SEEDS')
open(H + "/exp.py", "w").write(e)
t = open(H + "/tables.py").read()
t = t.replace('def long_table():\n    res = load("sq004")', 'def long_table(exp="sq004"):\n    res = load(exp)')
t = t.replace('''| +1000 | +3000 | +10000 | held-back at +10000, best seed |", "|---|---|---|---|---|---|---|---|"]''', '''| +1000 | +3000 | +10000 | held-back at +10000, best seed |", "|---|---|---|---|---|---|---|---|"]
    if exp == "sq007": out = ["| arm | fitted | steps to fit (median) | held at fit | +3000 | +10000 | +40000 | best seed at +40000 |", "|---|---|---|---|---|---|---|---|"]''')
t = t.replace('''        g = lambda key: float(np.mean([r["rec"][key] for r in rs]))
        out.append(''', '''        g = lambda key: float(np.mean([r["rec"][key] for r in rs]))
        if exp == "sq007":
            out.append(f"| {a} | {len(rs)}/{n} | {np.median([r['steps'] for r in rs]):.0f} | {g('0'):.3f} | {g('3000'):.3f} | {g('10000'):.3f} | {g('40000'):.3f} | {max(r['rec']['40000'] for r in rs):.2f} |"); continue
        out.append(''')
t = t.replace('elif e == "sq004": print(long_table())', 'elif e in ("sq004", "sq007"): print(long_table(e))')
open(H + "/tables.py", "w").write(t)
print("ok")
