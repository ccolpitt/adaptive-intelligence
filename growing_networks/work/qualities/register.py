import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol

W = "growing_networks/work/qualities/"
ENV = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 3 .venv/bin/python -W ignore "
SEEDS = list(range(12300, 12310))
PILOT = ("Tuning before registering, on seeds 1 to 3 (not in the registered seeds): I chose the learning rates (0.003 for the fixed networks, 0.03 for the grown one), the weight decay "
         "of the grown network (0.003) and its wait before adding a neuron (60 steps) so that every task learns within the step caps; I swapped three 'other skill' tasks of the count and grid sets that "
         "learned in under 10 steps (and4, or4, and3) for harder ones, because the forward-help ratio is unreadable when the from-nothing number is that small; and I changed the reader of the world-model score "
         "from one split to five-fold cross-validation because one split of 64 questions was too noisy. No result of the registered seeds was seen before this record.")

protocol.register(dict(
 id="q01-kit-known-answers", agent="qualities",
 question="Does the measuring kit ql.py (held-back accuracy, durability, relearning saving, forward help, head start, breadth, world-model score) return the known right value in cases where the right value is known?",
 hypothesis="Each measure has a case with a known answer: a network taught nothing has head start 0 and world-model excess 0; forward help with nothing taught first is exactly 0; durability is 1 when nothing is taught afterwards and below 1 after later tasks; a network taught shuffled answers (a control, thrown away) learns every training question but answers held-back questions no better than the commonest answer plus 0.1; a hidden layer built to hold the quantity is read at over 0.99 and noise is read near the commonest share. I expect all 17 checks to pass on every seed.",
 prediction={"all": [{"measure": "checks_passed", "arm": "kit", "is": ">=", "value": 17, "stat": "min"}]},
 arms={"kit": "the 17 checks of ql_test.py, one list entry per random start"},
 tasks=["add4 (arith set)", "add3", "max3", "equal3", "count6", "lit_less", "lit_equal", "B2"], representation="ordered code, descriptive instruction (slots used and operations)",
 seeds=SEEDS, budget={"max_steps": "4000 per teaching", "network": "32 hidden tanh neurons, Adam full batch"},
 command=ENV + W + "ql_test.py 12390 12391 12392  (other random starts; prints PASS or FAIL per check, writes nothing)",
 script=W + "ql_test.py", components={}, notes=PILOT))

REL = "related_first"
protocol.register(dict(
 id="q02-qualities-by-way-of-teaching", agent="qualities",
 question="Across ways of teaching the same task sets, does a higher world-model score go with higher forward help, breadth and durability (the project owner's hypothesis)?",
 hypothesis="The owner's hypothesis (section 2a of wiki/Formal definitions.md): learning that builds a model of the world helps later tasks. Findings M2 and P6 showed a grown network with weight decay answering many held-back sums where a large fixed network only memorised, so I expect the grown ways to show a higher held-back accuracy. But the world-model score can be raised by teaching the quantity directly (the 'aux_true' way asks for the inner quantity as a second output), and I do not expect that to raise forward help, because the reader would find the quantity without the hidden neurons being useful to other tasks. So I expect only a weak link across ways: the correlation of world-model excess with breadth, taken in each of the four task sets, below 0.3 in its median.",
 prediction={"all": [
   {"measure": "Mx", "arm": "aux_true", "is": ">=", "value": 0.25},
   {"measure": "breadth", "arm": "aux_true", "is": "<=", "than_arm": "fixed_alone", "times": 1.0},
   {"measure": "breadth", "arm": "grown_alone", "is": ">=", "than_arm": "fixed_alone", "times": 1.0},
   {"measure": "H_T", "arm": REL, "is": ">", "value": 0.0},
   {"measure": "breadth", "arm": "control_shuffled_related", "is": "<=", "than_arm": REL, "times": 1.0},
   {"measure": "rho_Mx_breadth_by_set", "arm": "all_cells", "is": "<", "value": 0.3}]},
 arms={"fixed_alone": "large fixed network (32 hidden neurons), ordered code, the target task alone (the plain control)",
       "grown_alone": "grown from one neuron, weight decay 0.003, target alone",
       "fixedwd_alone": "32 hidden neurons with weight decay 0.01, target alone",
       "small_alone": "fixed network of 8 hidden neurons, target alone",
       "scalar_alone": "numbers as one value on one input (numeric sets only)",
       "onehot_alone": "numbers as one input for each value (numeric sets only)",
       "related_first": "related simpler tasks first, one after another, then the target",
       "together": "related tasks and the target taught together in one training",
       "aux_true": "OWN WAY: target alone, with a second output asked for the true inner quantity",
       "grown_related": "grown network, related tasks first",
       "control_shuffled_related": "CONTROL, thrown-away network: related tasks first with shuffled (false) answers, then the true target",
       "all_cells": "every cell pooled; the measure is the Spearman correlation inside each task set"},
 tasks=["arith: n_add, add3, add4 | addsub, sub3, max3, equal3", "count: count3, count4, count6 | count5, majority5, parity4, parity6",
        "grid: strip1, strip2, lit_less | lit_diff, lit_equal, par4_s, par_s2", "bracket: B1, B2 | right3, precedence3, c_all_ops, n_mul"],
 representation="ordered code (scalar and one-input-per-value in two arms); instruction describes the slots read and the operations",
 seeds=SEEDS,
 budget={"cap_steps": "target 4000 fixed / 6000 grown; new tasks and related tasks 3000 fixed / 5000 grown", "optimizer": "Adam full batch, cross-entropy, one step = one exposure of every training question; two thirds of each task trained, one third held back",
         "cells": "4 task sets x 9 to 11 ways x 10 seeds"},
 command="cd . && " + ENV + W + "exp.py run --out q02 --seeds " + " ".join(map(str, SEEDS)),
 script=W + "cell.py", components={}, notes=PILOT + " Every question of every task in these sets is true (checked in ql_test.py by recomputing the answers from the rule). Shuffled-answer teaching appears only in the labelled control arm. Measures per arm are lists over task sets x seeds."))

protocol.register(dict(
 id="q03-early-signal", agent="qualities",
 question="Which signal that can be read cheaply while the target task is being learned, before any later task is taught, best predicts the breadth of the learning?",
 hypothesis="Candidate signals: world-model excess when half the training questions are right (M_mid) and when all are right (Mx); held-back accuracy of the target (G); exposures to learn the target (E_T); the participation ratio of the hidden activity (PR); the size of the first-layer weights (wnorm). From finding M2 (held-back accuracy rose where the small network found the rule) I expect held-back accuracy G to predict breadth better than the world-model score does, so the median absolute Spearman correlation with breadth (in each of the four task sets) is larger for G than for Mx.",
 prediction={"all": [{"measure": "abs_rho_breadth", "arm": "G", "is": ">=", "than_arm": "Mx", "times": 1.0}]},
 arms={"Mx": "world-model excess when the target is learned", "M_mid": "the same when half the training questions are right", "G": "held-back accuracy of the target", "E_T": "exposures to learn the target (negated)",
       "PR": "participation ratio of the hidden activity", "wnorm": "first-layer weight size (negated)"},
 tasks=["same cells as q02"], representation="as q02", seeds=SEEDS, budget={"note": "analysis of the q02 cells, no extra runs"},
 command="cd . && " + ENV + W + "analyse.py q02", script=W + "analyse.py", components={}, notes="Uses only the cells of q02. Correlations are computed inside each task set over all its ways and seeds, then the four values per signal are compared."))
print("registered")
