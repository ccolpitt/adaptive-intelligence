"""Registers selfpaced's round-eleven experiments (once each). Usage: .venv/bin/python growing_networks/work/selfpaced/register.py <id>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol
import sp
comp = protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"])
PY = ".venv/bin/python"
PRE = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 0 " + PY
REC = {
 "sp001-selfpaced-vs-laid-out": dict(
    question="Does one learner that runs all of its own practice (chooses the next task, leaves learned tasks alone, returns only to tasks a test finds wrong, tests on its own schedule) learn the 16 ladder tasks on one shared 40-neuron network with less work than learners whose practice is laid out for them?",
    hypothesis="Finding K3 (round six): most of a chooser's saving over a fixed order comes from not training tasks already learned. Finding E1: practising only slipped tasks matches practising all of them at a fifth of the work. A learner with both rules, whose test schedule is also its own, should cost clearly less than the fixed easy-to-hard order with practice on old tasks every step, and less than the fixed order with practice only on slipped tasks. I expect it to be level with round six's chooser, whose rule it extends (tuning seeds 1900-1909 showed 2.8 against 2.8 billion). Refuted if the self-paced learner's median work is not below 0.8 times that of the fixed order with practice on slipped tasks, or below that of the fixed order with practice at every step, or if any run does not learn all 16 tasks, or if it is more than 5 percent above the chooser.",
    prediction={"all": [{"measure": "work", "arm": "sp_base", "is": "<", "than_arm": "fixed_slip", "times": 0.8},
                        {"measure": "work", "arm": "sp_base", "is": "<", "than_arm": "fixed_all"},
                        {"measure": "work", "arm": "sp_base", "is": "<=", "than_arm": "chooser_lp", "times": 1.05},
                        {"measure": "solved", "arm": "sp_base", "is": ">=", "value": 1, "stat": "min"}]},
    arms={"fixed_all": "fixed easy-to-hard order; at every step train the new task and every earlier task", "fixed_slip": "fixed order; train the new task plus at most 2 earlier tasks a test found wrong; test every earlier task every 10 steps",
          "chooser_lp": "round six's learning-progress chooser (tests all 16 tasks every 25 steps)", "sp_base": "self-paced learner: rule a (learning-progress choice among tasks not believed right), rule b (test every task believed right, every 25 steps), rule c (a task found wrong goes back to open)"},
    seeds=list(range(2000, 2010)),
    command=PRE + " growing_networks/work/selfpaced/sp_run.py growing_networks/work/selfpaced/sp001.json 2000,2001,2002,2003,2004,2005,2006,2007,2008,2009 40 fixed_all,fixed_slip,chooser_lp,sp_base",
    notes="Settings of the self-paced learner chosen on seeds 1900-1909 (progress window 4, 10 percent random choice, test every 25 steps); alternatives tried there were within noise. Work in multiply-adds of chooser's ledger (bias connections left out)."),
 "sp002-cheap-slip-noticing": dict(
    question="Can the self-paced learner notice slipped tasks more cheaply than testing every learned task in full every 25 steps, without any task ending wrong?",
    hypothesis="Tests are a small part of the work (the work is in training steps and in repairing slips, as scaling found in round eight, where tests were 13 percent of the bill at 16 tasks). So cheaper ways to notice slips (test a quarter of each task's questions; test only the 2 tasks whose hidden neurons moved most; test every 5 steps after a new task is learned and less often after clean tests; and the combination) will not save as much as 5 percent of the total, and some will cost more because slips are found late. Refuted if any cheaper variant has median work below 0.95 times the plain 25-step test, or if tests are 10 percent or more of the plain learner's work.",
    prediction={"all": [{"measure": "test_share", "arm": "sp_base", "is": "<", "value": 0.10},
                        {"measure": "work", "arm": "sp_sample", "is": ">=", "than_arm": "sp_base", "times": 0.95},
                        {"measure": "work", "arm": "sp_adapt", "is": ">=", "than_arm": "sp_base", "times": 0.95},
                        {"measure": "work", "arm": "sp_topk", "is": ">=", "than_arm": "sp_base", "times": 0.95},
                        {"measure": "work", "arm": "sp_adapt_sample", "is": ">=", "than_arm": "sp_base", "times": 0.95},
                        {"measure": "solved", "arm": "sp_adapt_sample", "is": ">=", "value": 1, "stat": "min"}]},
    arms={"sp_base": "test every task believed right, in full, every 25 steps", "sp_sample": "as sp_base but a random quarter of each task's questions; a wrong answer in the sample marks the task slipped",
          "sp_adapt": "test period 5 to 50 steps: doubles after a clean test, back to 5 after a slip or a newly learned task", "sp_topk": "every 10 steps test only the 2 tasks with the largest drift (sum over hidden neurons of the size of the neuron's weights into that task's answer group times how much the neuron's incoming weights moved since that task was last tested)",
          "sp_adapt_sample": "adaptive period and a quarter of the questions"},
    seeds=list(range(2010, 2020)),
    command=PRE + " growing_networks/work/selfpaced/sp_run.py growing_networks/work/selfpaced/sp002.json 2010,2011,2012,2013,2014,2015,2016,2017,2018,2019 40 sp_base,sp_sample,sp_adapt,sp_topk,sp_adapt_sample",
    notes="Whether the run stops is decided by the learner: it stops only after a full test of every task finds all right, so no run can end with a wrong task unless it hits the 30,000-step cap (counted as not solved)."),
 "sp003-useless-and-too-hard-tasks": dict(
    question="Does the self-paced learner spend little on a task that teaches nothing (a copy of a task it knows, a task with coin-flip answers), and does its rule for adding neurons fire on a task that is too hard for the network's size and then learn it?",
    hypothesis="A copy of a known task is learned in a few steps because the shared neurons already answer it (cost under 2 percent of the work). A coin-flip task cannot be learned except by memorising 64 answers; the rule for adding neurons fires when nothing improves, and the rule to give up (after 3 additions with the loss not down by 20 percent) should stop paying for it, so it uses under 15 percent of the work. In a network that starts with 8 neurons and adds 4 when stuck, the ladder's largest bracket tasks are too hard at the start; adding neurons should fire on them (the task the learner had trained most in the window) and the learner should then learn them in every run.",
    prediction={"all": [{"measure": "share_copy", "arm": "extras_grow", "is": "<", "value": 0.02},
                        {"measure": "share_random", "arm": "extras_grow", "is": "<", "value": 0.15},
                        {"measure": "bracket_learned", "arm": "extras_grow", "is": ">=", "value": 1, "stat": "min"},
                        {"measure": "growth_on_bracket", "arm": "extras_grow", "is": ">=", "value": 0.5, "stat": "mean"}]},
    arms={"plain_grow": "the 16 ladder tasks, start 8 neurons, add 4 when stuck", "extras_grow": "the 16 ladder tasks plus copy_one_more and random_equal, same rules", "extras_fixed12": "the 18 tasks on 12 neurons that are never added to (too small for the bracket tasks), 6000 steps"},
    seeds=list(range(2020, 2030)),
    command=PRE + " growing_networks/work/selfpaced/sp_extras.py growing_networks/work/selfpaced/sp003.json 2020,2021,2022,2023,2024,2025,2026,2027,2028,2029",
    notes="share_* = share of the run's work spent training or testing that task; growth_on_bracket = share of neuron additions whose focus task (the task trained most in the last 30 steps) was one of B1 to B4; bracket_learned = 1 if B1 to B4 all right at the end."),
 "sp005-three-ratios-ladder": dict(
    question="Taught the 16 ladder tasks, how does one shared network grown by the self-paced learner (start 8 neurons, add 4 when stuck) compare with 16 separate networks grown from small with a warm-up (finding N4's yardstick), on learning compute, answering compute and stored numbers?",
    hypothesis="Round ten found one grown shared network 3.3 times the separate networks on the ladder with laid-out practice. A learner that skips learned tasks and practises only slipped ones removes the repair work that dominated that bill, so the learning compute ratio should fall to about 1. Answering a question runs every neuron of the shared layer, so answering compute per task will be higher than a separate network of just the neurons that task needed; memory is expected to be near that of separate networks. Predicted: learning compute ratio between 0.7 and 1.5 (median), answering ratio above 1.5, memory ratio above 0.7.",
    prediction={"all": [{"measure": "learn_ratio", "arm": "sp_grow", "is": "<", "value": 1.5}, {"measure": "learn_ratio", "arm": "sp_grow", "is": ">", "value": 0.7},
                        {"measure": "answer_ratio", "arm": "sp_grow", "is": ">", "value": 1.5}, {"measure": "memory_ratio", "arm": "sp_grow", "is": ">", "value": 0.7},
                        {"measure": "solved", "arm": "sp_grow", "is": ">=", "value": 1, "stat": "min"}]},
    arms={"sp_grow": "self-paced learner, start 8 neurons, add 4 when the summed loss of open tasks has not fallen 5 percent in 30 steps, give up a task after 3 additions with loss not down 20 percent"},
    seeds=list(range(2000, 2010)),
    command=PRE + " growing_networks/work/selfpaced/sp_run.py growing_networks/work/selfpaced/sp005.json 2000,2001,2002,2003,2004,2005,2006,2007,2008,2009 8 sp_grow  (separate networks: fresh_w.py on the same seeds)",
    notes="Ratios use the connection count (hidden and answer weights and biases, plus the direct input links of our network) for both sides; separate side taken from growshared's ledger (fresh_w). Answering ratio = connections to answer one question for a task, summed over the 16 tasks, shared over separate."),
 "sp004-different-operations-family": dict(
    question="On finding L6's family (different operations on the same two numbers), where laid-out practice with open weights cost 57 times separate networks at 16 tasks, what is the learning compute ratio of the self-paced learner at 4, 8 and 16 tasks?",
    hypothesis="The 57 came from repair work: each added task disturbed the others, slips piled up and lessons and tests multiplied (scaling, round eight; best laid-out recipe 19). A learner that does not train tasks it has learned, goes back only to slipped ones, and adds neurons only when stuck should pay far less of that. I looked at the learner on tuning seeds 100-103 before writing this (at 4, 8 and 16 tasks it cost about 0.8, 0.5 and 0.5 times the separate networks there), so this is a check on fresh seeds, not a blind prediction. Refuted if the median ratio at 16 tasks is 1.5 or more, or if the ratio at 16 tasks is more than twice the ratio at 4 tasks, or if any run leaves a task wrong.",
    prediction={"all": [{"measure": "learn_ratio", "arm": "n16", "is": "<", "value": 1.5}, {"measure": "learn_ratio", "arm": "n8", "is": "<", "value": 1.5}, {"measure": "learn_ratio", "arm": "n4", "is": "<", "value": 1.5},
                        {"measure": "learn_ratio", "arm": "n16", "is": "<", "than_arm": "n4", "times": 2.0}, {"measure": "solved", "arm": "n16", "is": ">=", "value": 1, "stat": "min"}]},
    arms={"n4": "first 4 operations (add, sub, max, absdiff)", "n8": "first 8 operations", "n16": "all 16 operations"},
    seeds=list(range(300, 310)),
    command=PRE + " growing_networks/work/selfpaced/sp_unrel.py eval 16 300,301,302,303,304,305,306,307,308,309 grow8_lr10  (and 8, 4)",
    notes="Learner: self-paced, start 8 neurons, add 4 when stuck, step size 0.1 (chosen on tuning seeds 100-103 among 10 settings; one setting for all three sizes). Separate side: unrelated's cached tuned size and step size per task, rerun on seeds 300-309. Both sides in unrelated's connection-count ledger. The learner has a private answer group per task (no selector input); the tasks share only the hidden layer."),
 "sp006-impossible-task-give-up": dict(
    question="When one task cannot be learned at the network's size and teaches nothing (the 486 questions of B3, each of 13 answer bits a fair coin flip), does the self-paced learner's rule to give up a task, after 3 additions of neurons that do not bring its loss down by a fifth, stop it paying for that task, and do the 16 ladder tasks still all get learned?",
    hypothesis="Without a give-up rule the rule that adds neurons when stuck keeps adding them for the coin-flip task up to the cap of 160 neurons (and, being a random table, it is then memorised at great cost). With the give-up rule, the learner pays for 3 additions and then leaves the task, so the coin-flip task takes under a quarter of the work. I ran 2 tuning seeds (1900, 1901) before writing this: give-up on cost 1.2 bn with 18 to 19 percent on the coin-flip task, off cost 4.7 to 5.1 bn with about 50 percent.",
    prediction={"all": [{"measure": "parked", "arm": "park_on", "is": ">=", "value": 0.8, "stat": "mean"}, {"measure": "share_hard", "arm": "park_on", "is": "<", "value": 0.25},
                        {"measure": "ladder_ok", "arm": "park_on", "is": ">=", "value": 1, "stat": "min"}, {"measure": "work", "arm": "park_on", "is": "<", "than_arm": "park_off", "times": 0.5}]},
    arms={"park_on": "ladder plus the coin-flip task; start 8 neurons, add 4 when stuck, give up a task after 3 additions with loss not down 20 percent", "park_off": "same without the give-up rule, stopped at 8000 steps", "plain_grow": "the 16 ladder tasks alone, same rules"},
    seeds=list(range(2030, 2040)),
    command=PRE + " growing_networks/work/selfpaced/sp_hard.py growing_networks/work/selfpaced/sp006.json 2030,2031,2032,2033,2034,2035,2036,2037,2038,2039",
    notes="share_hard = share of the run's work spent training or testing the coin-flip task; parked = 1 if the coin-flip task was given up; ladder_ok = 1 if all 16 ladder tasks are right at the end."),
 "sp007-same-network-laid-out-practice": dict(
    question="On the different-operations family, is the saving of the self-paced learner (sp004) due to its rules, or only to the network it is given (a shared hidden layer, a private answer group per task, step size 0.1)? Teach that same network by laid-out practice and compare.",
    hypothesis="Round eight (scaling) found that laid-out practice on a shared network with its own answer nodes per task still cost 19 times separate networks at 16 tasks, so I expect the network alone not to give the saving: laid-out practice on this network (fixed order, practice every step or only on slipped tasks) should cost clearly more than separate networks (ratio above 1.2), and the self-paced learner grown from 8 neurons should cost less than the self-paced learner on a fixed size, which should cost less than laid-out practice. Sizes of the fixed networks were chosen on tuning seeds 100-103 (32 neurons for all three arms at 16 tasks).",
    prediction={"all": [{"measure": "learn_ratio", "arm": "fixed_slip", "is": ">", "value": 1.2}, {"measure": "learn_ratio", "arm": "fixed_all", "is": ">", "value": 1.2},
                        {"measure": "learn_ratio", "arm": "sp_grow", "is": "<", "than_arm": "sp_fix"}, {"measure": "learn_ratio", "arm": "sp_fix", "is": "<", "than_arm": "fixed_slip"},
                        {"measure": "solved", "arm": "fixed_slip", "is": ">=", "value": 1, "stat": "min"}]},
    arms={"fixed_all": "fixed order, every earlier task trained at every step, 32 neurons", "fixed_slip": "fixed order, practice (up to 2 tasks) only on tasks a test found wrong, tests every 10 steps, 32 neurons",
          "sp_fix": "self-paced learner, 32 neurons all along", "sp_grow": "self-paced learner, start 8 neurons, add 4 when stuck"},
    seeds=list(range(300, 310)),
    command=PRE + " growing_networks/work/selfpaced/sp_ablate.py eval 16 300,301,302,303,304,305,306,307,308,309 32 32 32",
    notes="16 tasks only. Ratio = the arm's compute (connection count, unrelated's ledger) over the summed compute of unrelated's tuned separate networks on the same seed."),
 "sp008-pytorch-port": dict(
    question="Does the self-paced learner, rewritten from its rule text as an ordinary PyTorch program (autograd, torch.optim.Adam), learn the 16 ladder tasks from 8 neurons with about the same compute as the numpy version (sp005)?",
    hypothesis="The rules do not depend on the numpy code. A second, independent writing in PyTorch should give a median work within 15 percent of the numpy version's on the same starts and leave every task right. I ran 2 tuning seeds first (1900, 1901: 0.97 and 0.88 bn against about 0.85 for numpy).",
    prediction={"all": [{"measure": "ratio_to_numpy", "arm": "torch", "is": "<", "value": 1.15}, {"measure": "ratio_to_numpy", "arm": "torch", "is": ">", "value": 0.85}, {"measure": "solved", "arm": "torch", "is": ">=", "value": 1, "stat": "min"}]},
    arms={"torch": "PyTorch port of sp_grow (start 8 neurons, add 4 when stuck, give up after 3 additions); optimiser state restarts at every addition"},
    seeds=list(range(2000, 2010)),
    command=PRE + " growing_networks/work/selfpaced/sp_torch.py growing_networks/work/selfpaced/sp008.json 2000,2001,2002,2003,2004,2005,2006,2007,2008,2009",
    notes="ratio_to_numpy = work of the PyTorch run over work of the numpy run (sp005) on the same seed number (different random numbers, so not the same start). Not shown: a wall-clock saving."),
}
i = sys.argv[1]
protocol.register(dict(id=i, agent="selfpaced", tasks=sp.ORDER, representation="binary (3 nodes per number, +1/-1 digits)",
    budget={"lr": 0.02, "core": 0, "cap_steps": 30000}, components=comp, script=("growing_networks/work/selfpaced/sp_torch.py" if i.startswith("sp008") else "growing_networks/work/selfpaced/sp.py"), **REC[i]))
print("registered", i)
