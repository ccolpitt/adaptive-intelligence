"""Registers the joinsmall experiments (round eleven) BEFORE their registered runs. usage: register.py js001 [js002 ...]
Honest note carried in every record: the settings (jfinal in jrun.py FINAL) were chosen on tuning seeds 1000-1007 AFTER seeing the direction
of the effects (tuning showed that dropping the warm-up for a joined task and not using a part were the large effects); the predictions below
were written after that tuning and before any run on the test seeds 1100-1109."""
import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(1100, 1110))
C = dict(agent="joinsmall", representation="private answer nodes per task, tanh hidden neurons in shared groups, cross-entropy, Adam full batch; task families of growshared (bracket tasks B1..B4, 16-task ladder) and unrelated (ops)",
         components={}, budget={"max_steps_per_stage": 4000, "core": "4"},
         source="swarm/ROUND11.md; swarm/agents/joinsmall/brief.md; findings O1, N4, K1, L6, M6",
         seeds=SEEDS,
         notes=("Compute = multiply-adds in growshared's ledger: a training step on q questions costs 3 x C x q, a test C x q, C = connections used for one question; "
                "probe/check, warm-up, growth, practice and tests are charged. sepfinal = every task in a network of its own with the same code and the same family settings as jfinal "
                "(the fair 'every trick' separate side); sep_g = round ten's separate networks; fresh_w = finding N4's separate networks. Tuning seeds 1000-1007; test seeds 1100-1109. "
                "Predictions were written after tuning had shown the direction (see register.py)."))
CMD = "cd growing_networks/work/joinsmall && taskset -c 4 ../../../.venv/bin/python jrun.py FAMILY NTASKS 1100,...,1109 rows_final_FAMILY.json 'ARMS' ; then reports.py jsNNN"
which = sys.argv[1:]
ARM = {"fresh_w": "separate networks grown from small with a warm-up (N4)", "sep_g": "round ten's separate networks", "grp": "round ten's groups with the copy check, warm-up on every task",
       "sepfinal": "separate networks, joinsmall's code and settings", "jfinal": "groups: the copy check (or head-probe check for tasks with no earlier task of the same answer nodes), join if loss < 0.2 x ln 2, no warm-up for a joined task, whole group read",
       "jpart_fit": "jfinal, but the joined task reads only the smallest part (8,16,24,32 neurons) of the group that keeps the check loss under 0.1, widened by 16 on a stall before adding neurons",
       "jpart_corr": "jfinal, but the joined task starts on the 24 neurons whose outputs correlate best with its answers on the check questions, widened by 16",
       "jpart_probe": "jfinal, but the joined task starts on the 24 neurons with the largest probe-head weights, widened by 16",
       "j_lr05": "jfinal with shared neurons moving at half the learning rate", "j_lock": "jfinal with shared neurons locked, 8 new neurons per stall", "j_les1": "jfinal practising an old task at every step",
       "j_head20": "jfinal with 20 head-only steps before full training"}
if "js001" in which:
    protocol.register(dict(C, id="js001-join-without-warm-up", tasks=["B1", "B2", "B3", "B4"],
        question="On the four bracket tasks, on random starts not used for tuning, does a groups learner whose joined tasks skip the warm-up cost clearly less (median below 0.85 times, below 1 on 8 of 10 starts) than separate networks with the same tricks?",
        hypothesis="A task that joins a group already starts almost right (loss 0.01 to 0.04 on 32 questions, finding O1); the 10-step warm-up on 32 questions pulls the copied head away from that start, so skipping it for joined tasks saves steps: B3 in about 80 steps instead of 120 to 180. Whole cost about 0.85 of separate networks.",
        prediction={"all": [{"measure": "ratio_sep", "arm": "jfinal", "is": "<", "value": 0.9},
                            {"measure": "below_one", "arm": "jfinal", "is": ">=", "value": 0.8, "stat": "mean"},
                            {"measure": "b3_steps", "arm": "jfinal", "is": "<", "than_arm": "sepfinal", "times": 0.6},
                            {"measure": "ratio_sep", "arm": "grp", "is": ">", "value": 0.85},
                            {"measure": "all_right", "arm": "jfinal", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms={k: ARM[k] for k in ("fresh_w", "sep_g", "grp", "sepfinal", "jfinal")},
        command=CMD.replace("FAMILY NTASKS", "nested 4").replace("ARMS", "fresh_w;sep_g;grp;sepfinal;jfinal"), script="growing_networks/work/joinsmall/jg.py"))
if "js002" in which:
    protocol.register(dict(C, id="js002-join-on-a-part", tasks=["B1", "B2", "B3", "B4"],
        question="If a task that joins a group reads only a part of the group's neurons (chosen by the size that keeps the check loss low, by correlation with the new task's answers, or by the probe head's weights; widened before any neuron is added), does it cost less than reading the whole group?",
        hypothesis="No: a task such as B3 needs nearly all 40 neurons of its group (a head restricted to 24 neurons gives check loss 0.04 to 0.08 but the task then needs two to four times the steps), so steps lost exceed per-step cost saved.",
        prediction={"all": [{"measure": "ratio_jfinal", "arm": "jpart_fit", "is": ">", "value": 1.0}, {"measure": "ratio_jfinal", "arm": "jpart_corr", "is": ">", "value": 1.0},
                            {"measure": "ratio_jfinal", "arm": "jpart_probe", "is": ">", "value": 1.0}, {"measure": "all_right", "arm": "jpart_fit", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms={k: ARM[k] for k in ("jfinal", "jpart_fit", "jpart_corr", "jpart_probe")},
        command=CMD.replace("FAMILY NTASKS", "nested 4").replace("ARMS", "jfinal;jfinal@{part variants}"), script="growing_networks/work/joinsmall/jg.py"))
if "js003" in which:
    protocol.register(dict(C, id="js003-practice-on-old-tasks", tasks=["B1", "B2", "B3", "B4"],
        question="Does a smaller step size on shared neurons, locking shared neurons, practising every step, or head-only steps first, cost less than jfinal's practice (full step size on shared neurons, an old task practised every fourth step when a test shows it slipped)?",
        hypothesis="No: tuning showed shared neurons at half the step size and locked shared neurons both slow the joined task more than they save; practice is only about 8 percent of the joined learner's bill.",
        prediction={"all": [{"measure": "ratio_jfinal", "arm": "j_lr05", "is": ">", "value": 1.0}, {"measure": "ratio_jfinal", "arm": "j_lock", "is": ">", "value": 1.3},
                            {"measure": "ratio_jfinal", "arm": "j_les1", "is": ">", "value": 1.0}, {"measure": "ratio_jfinal", "arm": "j_head20", "is": ">", "value": 1.0}]},
        arms={k: ARM[k] for k in ("jfinal", "j_lr05", "j_lock", "j_les1", "j_head20")},
        command=CMD.replace("FAMILY NTASKS", "nested 4").replace("ARMS", "jfinal;j_*"), script="growing_networks/work/joinsmall/jg.py"))
if "js004" in which:
    protocol.register(dict(C, id="js004-whole-ladder", tasks=["ladder16"],
        question="On the 16-task ladder, with the head-probe check letting the small tasks join, does the groups learner cost clearly less (median below 0.85) than separate networks with the same tricks?",
        hypothesis="It is cheaper than separate networks but not clearly: the bill is 14 percent B2, 59 percent B3 and 26 percent B4 so the saving is bounded by B3's. About 0.93 times.",
        prediction={"all": [{"measure": "ratio_sep", "arm": "jfinal", "is": "<", "value": 1.0}, {"measure": "ratio_sep", "arm": "jfinal", "is": ">", "value": 0.85},
                            {"measure": "n_joined", "arm": "jfinal", "is": ">=", "value": 3, "stat": "min"}, {"measure": "all_right", "arm": "jfinal", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms={k: ARM[k] for k in ("fresh_w", "sep_g", "sepfinal", "jfinal")}, command=CMD.replace("FAMILY NTASKS", "ladder 16").replace("ARMS", "fresh_w;sep_g;sepfinal;jfinal"), script="growing_networks/work/joinsmall/jg.py"))
if "js005" in which:
    for n in (4, 8, 16):
        pass
    protocol.register(dict(C, id="js005-unrelated-operations", tasks=["ops4", "ops8", "ops16"],
        question="On different operations of the same two numbers, at 4, 8 and 16 tasks, does the check send every task to a network of its own, and does the cost stay near 1 times separate networks?",
        hypothesis="Yes: no task passes the check (loss under 0.2 x ln 2), so the learner is separate networks plus the cost of the checks, which grows with the number of groups: about 1.01, 1.03 and 1.06 times at 4, 8 and 16 tasks.",
        prediction={"all": [{"measure": "n_joined", "arm": "jfinal4", "is": "<=", "value": 0, "stat": "max"}, {"measure": "n_joined", "arm": "jfinal8", "is": "<=", "value": 0, "stat": "max"},
                            {"measure": "n_joined", "arm": "jfinal16", "is": "<=", "value": 0, "stat": "max"},
                            {"measure": "ratio_sep", "arm": "jfinal4", "is": "<", "value": 1.1}, {"measure": "ratio_sep", "arm": "jfinal8", "is": "<", "value": 1.1}, {"measure": "ratio_sep", "arm": "jfinal16", "is": "<", "value": 1.15},
                            {"measure": "ratio_sep", "arm": "jfinal16", "is": ">", "value": 1.0}]},
        arms={"jfinal4": "jfinal on 4 operations", "jfinal8": "jfinal on 8 operations", "jfinal16": "jfinal on 16 operations (the family's 16 tasks)", "sepfinal": "the same learner, one network per task"},
        command=CMD.replace("FAMILY NTASKS", "ops N").replace("ARMS", "fresh_w;sep_g;sepfinal;jfinal"), script="growing_networks/work/joinsmall/jg.py"))
print("registered", which)
