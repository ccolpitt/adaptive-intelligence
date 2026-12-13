"""Registers chooser's round-six experiments (once each). Usage: .venv/bin/python growing_networks/work/chooser/ch_register.py <id>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol
sys.path.insert(0, str(Path(__file__).resolve().parent))
import ch_core
comp = protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"])
CH = "fixed (easy to hard), random (any task each step), all (every task every step), lp (learning progress), loss (largest loss first), rev (hard to easy)"
REC = {
 "ch001-choosers-fixed-size": dict(
    question="Does a learner that picks its next task by learning progress learn all 16 ladder tasks on one shared network (40 hidden neurons, open weights) with less total work than the fixed easy-to-hard order and than a random order?",
    hypothesis="Learning progress skips tasks already learned and tasks that are stuck, so it wastes fewer steps than fixed order (which retrains every task in turn and meets old ones broken by new ones) and than random order (which visits learned tasks). Refuted if the median total work of lp is not below that of fixed and of random, or if any lp run fails to learn all 16 tasks within 40,000 steps.",
    prediction={"all": [{"measure": "work", "arm": "lp", "is": "<", "than_arm": "fixed"},
                        {"measure": "work", "arm": "lp", "is": "<", "than_arm": "random"},
                        {"measure": "solved", "arm": "lp", "is": ">=", "value": 1, "stat": "min"}]},
    arms={"fixed": "easy to hard, move on when learned", "random": "uniform random task each step (learned tasks included)",
          "all": "every task every step", "lp": "learning progress (older 4 minus newer 4 visit losses, 10% random unlearned task)",
          "loss": "largest loss first among unlearned", "rev": "hard to easy among unlearned",
          "randu": "extra: random among unlearned tasks", "lprel": "extra: relative learning progress"},
    seeds=list(range(1000, 1010)),
    command="taskset -c 3 .venv/bin/python growing_networks/work/chooser/ch_run.py growing_networks/work/chooser/ch001.json 1000,1001,1002,1003,1004,1005,1006,1007,1008,1009 40 fixed,random,all,lp,loss,rev,randu,lprel",
    notes="Work = multiply-adds, training steps 3x forward, tests 1x forward, a check of all tasks every 25 steps is charged. Pilot on seed 900 (H 40, one run per chooser) before registering."),
 "ch002-stall-fixed-small": dict(
    question="With only 12 hidden neurons (too few for all 16 tasks), when does each chooser stall, and on which task?",
    hypothesis="The stall (a task's count of wrong questions has not set a new low in 200 of its visits) fires first on one of the tasks that need capacity (calc or a bracket task B1 to B4, the tasks the all-tasks arm cannot finish with 16 neurons), in at least 80% of runs for the learning-progress chooser.",
    prediction={"all": [{"measure": "first_stall_on_big", "arm": "lp", "is": ">=", "value": 0.8, "stat": "mean"}]},
    arms={"lp": "learning progress", "fixed": "fixed order", "random": "random", "loss": "largest loss", "rev": "hard to easy", "all": "all tasks"},
    seeds=list(range(1000, 1010)),
    command="taskset -c 3 .venv/bin/python growing_networks/work/chooser/ch_run.py growing_networks/work/chooser/ch002.json 1000,1001,1002,1003,1004,1005,1006,1007,1008,1009 12 fixed,random,all,lp,loss,rev '' 12000",
    notes="Stalls are recorded, no neuron added. 'Big' = calc, B1, B2, B3, B4."),
 "ch003-grow-on-stall": dict(
    question="Starting with 4 hidden neurons and adding one at every stall, does a chooser end with fewer neurons than 40 and learn all 16 tasks?",
    hypothesis="A stall is a usable signal that capacity is lacking: with it, learning progress learns all 16 tasks in 10 of 10 runs and ends with a median of fewer than 40 hidden neurons.",
    prediction={"all": [{"measure": "solved", "arm": "lp", "is": ">=", "value": 1, "stat": "min"},
                        {"measure": "H_end", "arm": "lp", "is": "<", "value": 40}]},
    arms={"lp": "learning progress + grow on stall", "fixed": "fixed order + grow", "random": "random + grow", "loss": "largest loss + grow", "rev": "hard to easy + grow", "all": "all tasks + grow"},
    seeds=list(range(1000, 1010)),
    command="taskset -c 3 .venv/bin/python growing_networks/work/chooser/ch_run.py growing_networks/work/chooser/ch003.json 1000,1001,1002,1003,1004,1005,1006,1007,1008,1009 4 fixed,random,all,lp,loss,rev grow 60000",
    notes="Stall = 200 visits of a task with no new low in its wrong count; after a growth every task's counter restarts."),
 "ch004-progress-vs-skipping-learned": dict(
    question="Is the saving of the learning-progress chooser over fixed order due to progress itself, or only to skipping tasks that are already learned?",
    hypothesis="Progress adds nothing beyond skipping learned tasks: on fresh seeds the median work of lp is not below that of the random-among-unlearned chooser (randu) by more than 5 percent. Supported if lp work is not below 0.95 times randu work.",
    prediction={"all": [{"measure": "work", "arm": "lp", "is": ">=", "than_arm": "randu", "times": 0.95}]},
    arms={"lp": "learning progress", "randu": "random among unlearned tasks", "loss": "largest loss among unlearned", "fixed": "fixed order", "lprel": "relative progress"},
    seeds=list(range(1100, 1110)),
    command="taskset -c 3 .venv/bin/python growing_networks/work/chooser/ch_run.py growing_networks/work/chooser/ch004.json 1100,1101,1102,1103,1104,1105,1106,1107,1108,1109 40 fixed,lp,lprel,randu,loss",
    notes="Same setting as ch001 on fresh seeds. In ch001 (seeds 1000-1009) lp was 0.99 times randu in paired median and lower in 6 of 10 runs; this fixes the claim before fresh seeds are run."),
}
i = sys.argv[1]
protocol.register(dict(id=i, agent="chooser", tasks=ch_core.ORDER, representation="binary (3 nodes per number, +1/-1 digits)",
    budget={"lr": 0.02, "core": 3, "check_every": 25}, components=comp, script="growing_networks/work/chooser/ch_run.py", **REC[i]))
print("registered", i)
