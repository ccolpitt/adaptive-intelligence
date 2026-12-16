import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
W = "growing_networks/work/deepshallow/"
ENV = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore "
SEEDS = list(range(13100, 13110))
protocol.register(dict(
 id="ds01-kinds-of-learning-by-rule-of-teaching", agent="deepshallow",
 question="Which rules of teaching give learning that both learns the rule (high held-back accuracy) and lasts (durability above the commonest-answer share), and which give only memorising or only fragile rule-learning?",
 hypothesis="Findings M2/P6 and Q7: growing from one neuron with weight decay learns the rule (held-back accuracy 0.63 to 0.92) but is the least durable (0.01 to 0.33); a large fixed network memorises; teaching related tasks together lasts a little longer. I expect durability, not held-back accuracy, to be the wall: after two later tasks that share the answer neurons, every no-practice rule stays at the commonest-answer share, so almost no run is 'deep'. Locking old neurons while later tasks are taught (my own rule r27) should keep more of the target than plain growth, and showing the target again at growing intervals (r22, which is practice) should keep the most.",
 prediction={"all": [
   {"measure": "share_fragile_rule", "arm": "r04_grown_wd003", "is": ">=", "value": 0.5},
   {"measure": "share_memorised_any", "arm": "r01_fixed", "is": ">=", "value": 0.4},
   {"measure": "share_deep", "arm": "r04_grown_wd003", "is": "<=", "value": 0.10},
   {"measure": "D_excess", "arm": "r27_grown_wd003_lock", "is": ">", "than_arm": "r04_grown_wd003", "times": 1.0},
   {"measure": "D_excess", "arm": "r22_grown_wd003_revisit", "is": ">", "than_arm": "r27_grown_wd003_lock", "times": 1.0},
   {"measure": "G_excess", "arm": "r17_grown_wd003_overlearn", "is": "<", "than_arm": "r04_grown_wd003", "times": 1.0}]},
 arms={"r04_grown_wd003": "grown from one neuron, weight decay 0.003 (the way that learned the rule best in Q7)", "r01_fixed": "32 hidden neurons, no extras (plain control)",
       "r27_grown_wd003_lock": "r04, then the later tasks may only add new neurons (old neurons and output bias locked): a written rule", "r22_grown_wd003_revisit": "r04, and the target is shown again with the later tasks at steps 10, 20, 40, 80... (PRACTICE: not a no-practice rule)",
       "r17_grown_wd003_overlearn": "r04, kept learning after the first fit until the training loss is at most 0.05",
       "other": "27 rules in all, listed in dp.py (RULES): weight decay, growing, removing neurons after learning, related tasks together or first, input noise, weight noise, dropout, half the questions, overlearning, the curvature method (Levenberg-Marquardt), spaced revisits, widening after growth, low learning rate for later tasks, locking"},
 tasks=["add3, add4, sub3 (arith)", "count6", "lit_less", "B2 (bracket)"], representation="ordered code, descriptive instruction (slots read and operations), as qualities/ql.py",
 seeds=SEEDS, budget={"cap_steps": "4000 to 8000 by rule; later tasks 3000 fixed / 5000 grown", "optimizer": "Adam full batch, cross-entropy (LM for r20)", "runs": "27 rules x 6 tasks x 10 starts = 1,620"},
 command="cd . && " + ENV + W + "exp.py --out ds01 --seeds " + " ".join(map(str, SEEDS)),
 script=W + "dp.py", components={}, notes="Tuning disclosed: I ran a smoke test of all rules on add3 seed 1 and B2 seed 2 (seeds outside the registered range) to fix the code; as a result I dropped the three rules that pull the weights toward the old weights (anchor 1 and 10) because they took 10 to 18 seconds a run and kept at most 0.09 of the target. Kinds are classified with thresholds written at the top of dp.py before any registered run: memorised if held-back accuracy is at most 0.10 above the commonest-answer share; deep if it is at least 0.25 above and durability is at least 0.25 above the commonest-answer share of the training answers. Every answer taught is true."))
print("registered")
