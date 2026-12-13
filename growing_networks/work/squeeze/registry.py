"""Registrations (written before each run) for agent `squeeze`, round eight."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../.."))
sys.path.insert(0, ROOT)
from swarm import protocol

REP = "sums/differences and comparisons: symbols at 3 slots with one learned 4-number vector per symbol; calculator and pointer: one-hot inputs; one hidden layer, softmax answer, cross-entropy"
COMP = ["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"]
SEEDS = list(range(8200, 8210))
SCRIPT = "growing_networks/work/squeeze/exp.py"
ID = {"sq001": "sq001-size-vs-held-back", "sq002": "sq002-ways-of-squeezing", "sq003": "sq003-kinds-of-neuron-squeezed",
      "sq004": "sq004-train-longer", "sq005": "sq005-headline-on-new-seeds",
      "sq009": "sq009-how-patient-to-grow", "sq008": "sq008-grow-with-decay-new-seeds", "sq006": "sq006-grow-with-decay-then-prune", "sq007": "sq007-train-much-longer-small-decay"}
NOTES = {
    "sq001": "heldfit = share of held-back questions right at the first step at which every training question is right; -1 when the run never got there (cap: 8000 steps sums, 3000 compare, 4000 others). Median over 10 seeds. fit = 1 if it got there.",
    "sq002": "heldfit as in sq001; work = nonzero connections used per question, None when not fit. Large sizes: sums 20, compare 20, calc 16, pointer 16. wd_L = weight decay 0.1; act_L = cost 0.03 x mean sum of |hidden activity|; prune_L = remove smallest connections in fifths/tenths/twentieths while a 100-step retrain keeps every training question right; grow = start at 1 neuron, add one when the loss falls under 1% in 200 steps; small_wd = sums 6, compare 2, calc 4, pointer 4 neurons with decay 0.01.",
    "sq003": "as sq001/sq002; softmax group size = d, the length of the query and key vectors; product size = hidden product neurons.",
    "sq004": "gain10000 = held-back accuracy 10000 steps after the training questions were all right minus held-back accuracy at that moment (0 when never right within 20000 steps).",
    "sq005": "headline cells of sq001 and sq002 repeated on seeds 8300 to 8309, nothing re-tuned.",
    "sq006": "grow = start at 1 neuron, add one when the loss falls under 1% in 200 steps, stop at the first fit (cap 8000 steps sums, 4000 others, at most 40 neurons); grow_wd adds decay 0.01; grow_wd_prune then removes connections while a 100-step retrain keeps every training question right. heldfit -1 when never fit.",
    "sq007": "gain40000 = held-back accuracy 40000 steps after the training questions were all right minus held-back accuracy at that moment (0 when never right within 60000 steps). 8 seeds.",
}


def P(measure, arm, op, value=None, than=None, times=1.0, stat="median"):
    d = {"measure": measure, "arm": arm, "is": op, "stat": stat}
    if than: d.update(than_arm=than, times=times)
    else: d["value"] = value
    return d


SPEC = {}
SPEC["sq001"] = dict(
    question="Across four tasks, is the smallest network that fits the training questions also the one that answers held-back questions best, and is there a size beyond which it falls to chance?",
    hypothesis="Where a short rule exists in the data and a small network can only fit by finding it (sums and differences, comparisons, calculator), the smallest sizes that fit answer the most held-back questions and large sizes memorise. Where the held-back pairings cannot be reached from the trained ones by a flat network (pointer), no size helps. Round seven and the pilots on tuning seeds 8100 to 8104 pointed this way for sums (h6 with decay 0.10, h20 0.03) but not firmly for the others.",
    prediction={"all": [
        P("heldfit:sumdiff", "add_wd_h6", ">", than="add_wd_h20", times=1.5),
        P("heldfit:sumdiff", "add_wd_h20", "<", 0.10),
        P("heldfit:compare", "add_plain_h2", ">", than="add_plain_h40", times=1.0),
        P("heldfit:calc", "add_plain_h4", ">", than="add_plain_h32", times=1.0),
        P("heldfit:pointer", "add_plain_h32", "<", 0.10),
        P("heldfit:pointer", "add_wd_h4", "<", 0.10)]},
    arms={"add_plain_h<H>": "H adding (tanh) neurons, no decay, stopped at the first step every training question is right",
          "add_wd_h<H>": "H adding neurons with weight decay 0.01 on the first-layer weights and symbol vectors",
          "base_commonest": "always the commonest trained answer", "base_nearest": "copy the nearest trained question", "base_swap_rule": "a op b answered from b op a when that is trained"},
    tasks=["sumdiff", "compare", "calc", "pointer"],
    budget={"lr": 0.03, "optimizer": "Adam full batch", "caps": "8000 steps sums, 3000 compare, 4000 calc and pointer", "sizes": {"sumdiff": [3, 4, 6, 8, 12, 20, 40], "compare": [1, 2, 4, 8, 20, 40], "calc": [3, 4, 6, 8, 16, 32], "pointer": [4, 6, 8, 16, 32]}, "held_back": "a third: random third (sums, compare, per seed), 4 of 12 operator-and-b pairings (calc), answer == (pointer + shift) mod 3 (pointer)"})
SPEC["sq002"] = dict(
    question="Which way of squeezing gives the best held-back accuracy for the least work: weight decay, a cost on activity, removing connections after training, growing from nothing, or fewer neurons?",
    hypothesis="Removing connections after training cuts work by more than half on every task without changing what the network answers. Weight decay and an activity cost applied at a large size do not lift sums (the network is right on its training questions after tens of steps, before either cost bites). Fewer neurons is what lifts sums.",
    prediction={"all": [
        P("work:sumdiff", "prune_L", "<", than="plain_L", times=0.5),
        P("work:compare", "prune_L", "<", than="plain_L", times=0.5),
        P("work:calc", "prune_L", "<", than="plain_L", times=0.5),
        P("work:pointer", "prune_L", "<", than="plain_L", times=0.5),
        P("heldfit:sumdiff", "act_L", "<", than="plain_L", times=1.2),
        P("heldfit:sumdiff", "small_wd", ">", than="wd_L", times=1.5)]},
    arms={"plain_L": "large network, plain, first fit", "wd_L": "large network, decay 0.1", "act_L": "large network, cost 0.03 on activity", "prune_L": "large network trained plain then pruned", "grow": "grow from one neuron", "small_wd": "small network with decay 0.01"},
    tasks=["sumdiff", "compare", "calc", "pointer"],
    budget={"lr": 0.03, "caps": "as sq001", "large": {"sumdiff": 20, "compare": 20, "calc": 16, "pointer": 16}, "small": {"sumdiff": 6, "compare": 2, "calc": 4, "pointer": 4}})
SPEC["sq003"] = dict(
    question="Does squeezing change which kind of neuron answers held-back questions: adding, product, or a softmax group?",
    hypothesis="Product neurons do not answer held-back calculator pairings better than adding neurons at any size (pr003), flat product networks stay near zero on the pointer task, and the softmax group answers held-back pointer pairings fully at every size from 2 up, with or without decay, because the reuse is built into the part (pr004).",
    prediction={"all": [
        P("heldfit:calc", "prod_plain_h4", "<", than="add_plain_h4", times=1.2),
        P("heldfit:pointer", "prod_plain_h16", "<", 0.15),
        P("heldfit:pointer", "softmax_plain_h2", ">", 0.95),
        P("heldfit:pointer", "softmax_wd_h2", ">", 0.95),
        P("heldfit:pointer", "softmax_plain_h6", ">", 0.95)]},
    arms={"prod_plain_h<H>": "H product neurons", "prod_wd_h<H>": "with decay 0.01", "softmax_plain_h<d>": "softmax group, vectors of length d", "softmax_wd_h<d>": "with decay", "add_plain_h4": "control", "<kind>_grow_h1": "grown from one", "prod_prune_h16": "16 product neurons then pruned"},
    tasks=["calc", "pointer"], budget={"lr": 0.03, "caps": "4000 steps"})
SPEC["sq004"] = dict(
    question="Does held-back accuracy on sums rise long after the training sums are all right if training goes on with weight decay, and at what cost?",
    hypothesis="Not in this setting. Round seven trained only to the first fit; Adam with decay on the first layer keeps the memorised table and the gain 10000 steps later is under 0.10 at every size and decay tried (pilot, tuning seeds, 3 seeds: held-back 0.03 to 0.12 at every checkpoint up to 20000 steps).",
    prediction={"all": [P("gain10000:sumdiff", a, "<", 0.10, stat="mean") for a in ("h8_wd0.1", "h20_wd0.01", "h20_wd0.1", "h20_wd0.3")]},
    arms={"h<H>_wd<W>": "H hidden neurons, weight decay W, training continued 10000 steps after every training sum is right"},
    tasks=["sumdiff"], budget={"lr": 0.03, "max_steps": 20000, "checkpoints after fit": [0, 1000, 3000, 10000]})
SPEC["sq005"] = dict(
    question="Do the headline contrasts of sq001 and sq002 hold on seeds that were not used?",
    hypothesis="Yes: small beats large on sums with decay (1.5 times), small is not worse than large on compare and calculator, pruning halves the work on compare and calculator, and a softmax group of 2 answers held-back pointer pairings (above 0.95).",
    prediction={"all": [
        P("heldfit:sumdiff", "small", ">", than="large", times=1.5),
        P("heldfit:compare", "small", ">", than="large", times=1.0),
        P("heldfit:calc", "small", ">", than="large", times=1.0),
        P("work:compare", "prune_L", "<", than="plain_L", times=0.5),
        P("work:calc", "prune_L", "<", than="plain_L", times=0.5),
        P("heldfit:pointer", "softmax_h2", ">", 0.95)]},
    arms={"small": "sums: 6 neurons, decay 0.01; compare 2; calc 4; pointer 4", "large": "sums 20 with decay; compare 40; calc 32; pointer 32", "plain_L": "sizes 20/20/16/16", "prune_L": "same, pruned", "softmax_h2": "group of length 2"},
    tasks=["sumdiff", "compare", "calc", "pointer"], budget={"lr": 0.03, "caps": "as sq001"})


SPEC["sq006"] = dict(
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


NOTES["sq008"] = "grow_wd<W> = start at 1 neuron, add one when the loss falls under 1% in 200 steps (500 in _patient), decay W on the first-layer weights and symbol vectors, stop at the first fit. Seeds 8300 to 8309, never used before; settings from sq006 (decay 0.01) and the tuning seeds."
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


NOTES["sq009"] = "grow_w<W> = grown from one neuron with decay 0.01, add a neuron only when the loss has fallen under 1% over W steps; cap 24000 steps; at most 40 neurons. heldfit -1 when never fit. Seeds 8300 to 8309."
SPEC["sq009"] = dict(
    question="How long should a growing network wait before adding a neuron, when it is grown from one neuron with weight decay and stopped at the first fit?",
    hypothesis="Waiting longer lets the decay act on each size before it is enlarged, so the network that first fits is smaller or has found more of the rule: held-back sums rise with the waiting time (sq008 saw 0.58 and 0.61 at 500 steps against 0.46 and 0.35 at 200, with fits on 5 and 10 of 10), and at 2000 steps the cap of 24000 steps starts to cost fits.",
    prediction={"all": [
        P("heldfit:sumdiff", "grow_w500", ">", than="grow_w200", times=1.1, stat="mean"),
        P("heldfit:sumdiff", "grow_w1000", ">", than="grow_w200", times=1.1, stat="mean"),
        P("heldfit:sumdiff", "grow_w100", "<", than="grow_w500", times=1.0, stat="mean"),
        P("fit:sumdiff", "grow_w2000", "<", 0.95, stat="mean")]},
    arms={"grow_w<W>": "wait W steps of under 1 percent fall before adding"}, tasks=["sumdiff"], budget={"lr": 0.03, "cap": 24000, "decay": 0.01})


def register(exp, seeds=None):
    s = SPEC[exp]
    cmd = f"taskset -c 3 .venv/bin/python growing_networks/work/squeeze/exp.py {exp}"
    protocol.register(dict(id=ID[exp], agent="squeeze", question=s["question"], hypothesis=s["hypothesis"], prediction=s["prediction"],
                           arms=s["arms"], tasks=s["tasks"], representation=REP, seeds=(list(range(8300, 8310)) if exp == "sq005" else list(range(8200, 8208)) if exp == "sq007" else SEEDS),
                           budget=s["budget"], command=cmd, script=SCRIPT, components=protocol.component_versions(COMP),
                           follows=["lg006-held-back-sums-size-and-decay", "pr003-held-back-products", "pr004-found-softmax"]))
