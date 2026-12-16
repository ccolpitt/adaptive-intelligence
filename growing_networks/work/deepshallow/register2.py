import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
W = "growing_networks/work/deepshallow/"
ENV = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore "
S3 = list(range(13110, 13120)); S4 = list(range(13150, 13160))
arms3 = {"r04_grown_wd003": "grown from one neuron, weight decay 0.003 (reference; same as ds01)",
 "r31_grown_wd003_range": "r04, and each later task is taught with its loss counted only over the answer values that task uses (OUTSIDE HAND: the teacher tells the later task's answer range; removed when the network picks its own output channel, as in finding Q4 / the channels agent)",
 "r32_grown_wd003_range_lock": "r31, and while a later task is taught, the old neurons and the output bias are locked and only new neurons (added by the growth rule) learn (a written rule; the teacher says when a later task begins)",
 "r33_fixed_range": "32 fixed neurons, answer range only (no lock possible: no spare neurons)",
 "r34_grown_wd01_range_lock": "as r32 with weight decay 0.01", "r35_grown_together_range_lock": "as r32 but the related simpler tasks are taught together with the target",
 "r36_grown_prune_range_lock": "as r32 and unneeded neurons removed after the target is learned"}
protocol.register(dict(
 id="ds03-answer-range-and-lock-for-durability", agent="deepshallow",
 question="Can durability with no practice of the target be raised, while keeping the held-back accuracy of growing with weight decay, by (a) teaching each later task with its loss over only its own answer values and (b) locking the old neurons while later tasks are taught?",
 hypothesis="In ds01 the grown network with weight decay (r04) learned the rule and kept almost none of it after two later tasks (a smoke test on 4 tasks of seeds 1 to 5, not registered seeds, saw durability 0.02 to 0.33). The two mechanisms I suspect: (1) a later task that uses few answer values trains the answer neurons of the target's answer values down (cross-entropy over all answer neurons pushes unused values down), (2) later training rewrites the shared hidden neurons. Range-only loss (r31) should fix part of (1) and locking alone (r27 in ds01) part of (2); both together (r32) should keep the target. This is the gain-from-two-outside-hands that must later be removed.",
 prediction={"all": [
   {"measure": "share_deep", "arm": "r32_grown_wd003_range_lock", "is": ">=", "value": 0.5},
   {"measure": "share_deep", "arm": "r31_grown_wd003_range", "is": "<=", "value": 0.2},
   {"measure": "share_deep", "arm": "r04_grown_wd003", "is": "<=", "value": 0.1},
   {"measure": "G_excess", "arm": "r32_grown_wd003_range_lock", "is": ">=", "than_arm": "r04_grown_wd003", "times": 0.95},
   {"measure": "share_later_learned", "arm": "r32_grown_wd003_range_lock", "is": ">=", "value": 0.9},
   {"measure": "share_lasting_memorised", "arm": "r33_fixed_range", "is": ">=", "value": 0.2}]},
 arms=arms3, tasks=["add3, add4, sub3 (arith)", "count6", "lit_less", "B2 (bracket)"], representation="as ds01", seeds=S3,
 budget={"runs": "7 rules x 6 tasks x 10 starts = 420", "later tasks": "two true later tasks of another skill, taught one after the other, 3000 steps (fixed) or 5000 (grown) at most"},
 command="cd . && " + ENV + W + "exp.py --out ds03 --seeds " + " ".join(map(str, S3)) + " --rules " + " ".join(arms3),
 script=W + "dp.py", components={}, follows=["ds01-kinds-of-learning-by-rule-of-teaching"],
 notes="Registered at about 02:40 UTC while ds01 was still running and before any ds03 run; ds01 partial results (about 400 of 1,620 runs, all seeds 13100 to 13102) had shown durability at or below the commonest-answer share for every no-practice rule except locking on one task. The two outside hands (answer range given by the teacher, and the teacher saying when a later task begins so the old neurons are locked) are declared; what would remove them: the network picks its own output channel (channels agent) and a written growth-and-lock rule triggered by the instruction input. Every answer taught is true."))
armsd4 = {"r01_fixed": "32 fixed neurons, plain", "r04_grown_wd003": "grown with weight decay", "r32_grown_wd003_range_lock": "grown, answer range, lock", "r35_grown_together_range_lock": "as r32 with related tasks together", "r33_fixed_range": "fixed, answer range"}
protocol.register(dict(
 id="ds04-early-sign-and-confirmation", agent="deepshallow",
 question="On random starts that played no part in choosing rules (13150 to 13159), (a) do the kinds of learning found in ds01 and ds03 repeat, and (b) is there a signal read when the target is first learned (before any later task) that predicts held-back accuracy and the kind of learning?",
 hypothesis="Finding Q7: small first-layer weights went with later breadth between ways of teaching, not between runs of one way. I expect the same here: the size of the first-layer weights per live neuron (and the number of live neurons) separates the rules that learn the rule from those that memorise (rank correlation with held-back accuracy above the commonest answer of at least 0.5 across all runs) but predicts nothing within one rule (median absolute rank correlation inside one rule below 0.3). Signals tried: size of first-layer weights, weight size per live neuron, live neurons, participation ratio of the hidden activity, mean margin of the right answer over the runner-up, training loss, exposures to learn. The signals and their direction are fixed here before ds04 is read; the threshold rule is fit on ds01 and ds03 only.",
 prediction={"all": [{"measure": "rho_all_runs_best_signal_vs_G_excess", "arm": "all", "is": ">=", "value": 0.5},
                     {"measure": "median_abs_rho_within_rule", "arm": "all", "is": "<", "value": 0.3},
                     {"measure": "share_deep", "arm": "r32_grown_wd003_range_lock", "is": ">=", "value": 0.5},
                     {"measure": "share_deep", "arm": "r01_fixed", "is": "<=", "value": 0.05}]},
 arms={**armsd4, "all": "all runs pooled"}, tasks=["add3, add4, sub3 (arith)", "count6", "lit_less", "B2 (bracket)"], representation="as ds01", seeds=S4,
 budget={"runs": "5 rules x 6 tasks x 10 starts = 300"}, command="cd . && " + ENV + W + "exp.py --out ds04 --seeds " + " ".join(map(str, S4)) + " --rules " + " ".join(armsd4),
 script=W + "dp.py", components={}, follows=["ds03-answer-range-and-lock-for-durability"], notes="Rules and thresholds fixed before ds04 runs. The early sign is read from the network when the target is first learned: nothing from the later tasks is used."))
print("ok")
