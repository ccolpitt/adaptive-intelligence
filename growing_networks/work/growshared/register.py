import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(700, 710))
C = dict(agent="growshared", representation="shared answer nodes (one per answer value), tanh hidden neurons, cross-entropy, Adam full batch; copyadapt's task families (bracket tasks B1..B4, the 16-task ladder)",
         components={}, budget={"max_steps_per_stage": 4000, "core": "0"},
         source="swarm/ROUND10.md; swarm/agents/growshared/brief.md; finding N4 (2.0 to 2.55 times); findings K1, L4, M4, M6, M2",
         tasks=["B1", "B2", "B3", "B4"], seeds=SEEDS,
         notes=("Compute = multiply-adds in the ledger of unrelated/ul.py and decide: a training step on q questions costs 3 x C x q, a test C x q, C = connections used to answer one question "
                "(hidden weights and biases, answer weights and biases, counting only input columns that are not constant on the tasks the network has seen). Warm-up, growth, checks, lessons and tests are charged. "
                "fresh_w = copyadapt's separate networks grown from small with a warm-up (the figure N4 used). sep_g = this round's learner (growshared/gg.py) with every task in its own network: the fair 'every trick' separate side. "
                "Settings chosen on tuning seeds 600-607; test seeds 700-709 were never used for tuning. Tuning logs: growing_networks/work/growshared/sweep_*.log."))
CMD = "cd growing_networks/work/growshared && taskset -c 0 ../../../.venv/bin/python final.py nested 700,701,...,709 rows_final_nested.json fresh_w,fixed,sep_g,all1,grp,... ; then reports.py "
ARMS_ALL = {"fresh_w": "separate networks grown from small with a warm-up (copyadapt)", "fixed": "one fixed-size shared network, 64 neurons, weights open, lessons on damaged tasks (rounds six to eight)",
            "sep_g": "separate networks, this round's grown learner, one network per task", "all1": "ONE shared network that starts at 16 neurons and grows, weights open, lessons only on damaged tasks, a warm-up per task",
            "grp": "shared groups: a task joins the group where its starting loss is lowest if that is below 0.5 x ln 2, else it starts its own group"}
which = sys.argv[1]
if which == "1":
    protocol.register(dict(C, id="gs001-both-sides-one-ledger",
        question="On the four bracket tasks, in one code base and one ledger, how much more compute does the fixed-size shared network need than separate networks grown from small with a warm-up, and how many steps does it save on B3?",
        hypothesis="Finding N4 reproduces on new random starts: the fixed shared network costs about twice the separate grown networks (2.0 to 2.55) and learns B3 in under a third of the steps.",
        prediction={"all": [{"measure": "ratio_fresh", "arm": "fixed", "is": ">", "value": 1.8},
                            {"measure": "b3_steps", "arm": "fixed", "is": "<", "than_arm": "fresh_w", "times": 0.3},
                            {"measure": "all_right", "arm": "fixed", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "all_right", "arm": "fresh_w", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms={k: ARMS_ALL[k] for k in ("fresh_w", "fixed")}, command=CMD, script="growing_networks/work/growshared/final.py"))
if which == "2":
    protocol.register(dict(C, id="gs002-one-grown-shared-network",
        question="If ONE shared network starts at 16 neurons and grows only when a new task stalls (weights open, a warm-up per task, lessons only on tasks found damaged), does it cost less than separate networks that get the same growth and warm-up code?",
        hypothesis="Growing helps the shared network a lot (it is cheaper than the fixed 64-neuron one) but it still costs more than separate networks given the same tricks, because the last bracket task B4 gains nothing from the earlier ones and pays for a bigger network and for lessons.",
        prediction={"all": [{"measure": "ratio_fresh", "arm": "all1", "is": ">", "than_arm": "sep_g", "times": 1.0},
                            {"measure": "ratio_fresh", "arm": "all1", "is": "<", "than_arm": "fixed", "times": 0.8},
                            {"measure": "b3_steps", "arm": "all1", "is": "<", "than_arm": "sep_g", "times": 0.75},
                            {"measure": "all_right", "arm": "all1", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms={k: ARMS_ALL[k] for k in ("fixed", "sep_g", "all1")}, command=CMD, script="growing_networks/work/growshared/final.py"))
if which == "3":
    protocol.register(dict(C, id="gs003-groups-with-a-reuse-check",
        question="If a new task is first checked against what the shared network already knows (one forward pass on 32 of its questions) and joins that network only when it already answers them well, otherwise starts its own small network, does the whole set cost less than separate networks given the same tricks?",
        hypothesis="B3 starts almost learned inside the group that holds B2 (loss near 0.02), B4 starts worse than a fresh network inside any group, so the check puts B2 with B3 and B4 alone. Sharing then pays only where it helps: total compute is below the separate networks (sep_g) by at least 3 percent and below the grown separate networks of N4 (fresh_w).",
        prediction={"all": [{"measure": "ratio_fresh", "arm": "grp", "is": "<", "than_arm": "sep_g", "times": 0.97},
                            {"measure": "ratio_fresh", "arm": "grp", "is": "<", "value": 0.9},
                            {"measure": "b3_steps", "arm": "grp", "is": "<", "than_arm": "sep_g", "times": 0.75},
                            {"measure": "all_right", "arm": "grp", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms={k: ARMS_ALL[k] for k in ("fresh_w", "sep_g", "grp")}, command=CMD, script="growing_networks/work/growshared/final.py"))
if which == "4":
    protocol.register(dict(C, id="gs004-where-the-shared-bill-goes",
        question="In the ONE grown shared network (gs002's all1 arm), how much of the bill is training the new task at the size a separate network would have, how much is the network being larger than that, how much is practice on old tasks, and how much is tests?",
        hypothesis="Most of the extra cost sits in the last bracket task: a network larger than a separate one would need plus practice on old tasks together are more than 40 percent of the shared bill, and the last task B4 alone is more than half of it.",
        prediction={"all": [{"measure": "share_size_excess_plus_lessons", "arm": "all1", "is": ">", "value": 0.4},
                            {"measure": "share_b4", "arm": "all1", "is": ">", "value": 0.5}]},
        arms={"all1": ARMS_ALL["all1"]}, command=CMD + "(analysis from the rows of gs002)", script="growing_networks/work/growshared/reports.py"))
if which == "5":
    protocol.register(dict(C, id="gs005-how-fast-to-add-neurons",
        question="Does adding neurons one at a time, four at a time, eight at a time or by half the current size change the compute of the grown shared network and of the grown separate networks?",
        hypothesis="Adding one neuron at a time is much worse for both (stalls are detected every 20 steps, so one neuron per 20 steps is slow): at least 1.3 times the compute of eight at a time.",
        prediction={"all": [{"measure": "compute", "arm": "all1_g1", "is": ">", "than_arm": "all1", "times": 1.3},
                            {"measure": "compute", "arm": "sep_g_g1", "is": ">", "than_arm": "sep_g", "times": 1.3}]},
        arms={"all1": "eight at a time (the base)", "all1_g1": "one at a time", "all1_g4": "four at a time", "all1_half": "half the size at a time",
              "sep_g": "separate, eight at a time", "sep_g_g1": "separate, one at a time", "sep_g_g4": "separate, four at a time", "sep_g_half": "separate, half the size at a time"},
        command=CMD.replace("fresh_w,fixed,sep_g,all1,grp,...", "all1,all1_g1,all1_g4,all1_half,sep_g,sep_g_g1,sep_g_g4,sep_g_half"), script="growing_networks/work/growshared/final.py"))
if which == "6":
    protocol.register(dict(C, id="gs006-ladder-groups",
        question="On the whole 16-task ladder, does the checked, grouped shared network cost less than separate networks given the same tricks, with every task right?",
        hypothesis="The ladder's bill is dominated by B2, B3 and B4 (over 90 percent), so the ladder behaves like the four bracket tasks: groups cost about as much as sep_g or a little less, and one network for all 16 costs more.",
        prediction={"all": [{"measure": "ratio_fresh", "arm": "grp", "is": "<", "than_arm": "sep_g", "times": 1.0},
                            {"measure": "ratio_fresh", "arm": "all1", "is": ">", "than_arm": "sep_g", "times": 1.0},
                            {"measure": "all_right", "arm": "grp", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "all_right", "arm": "all1", "is": ">=", "value": 1.0, "stat": "min"}]},
        tasks=["copy", "not", "and", "or", "same", "different", "expr3", "equal", "less", "one_more", "add", "calc", "B1", "B2", "B3", "B4"],
        arms={k: ARMS_ALL[k] for k in ("fresh_w", "sep_g", "all1", "grp")}, command=CMD.replace("nested", "ladder").replace("rows_final_nested", "rows_final_ladder").replace("fresh_w,fixed,sep_g,all1,grp,...", "fresh_w,sep_g,all1,grp"), script="growing_networks/work/growshared/final.py"))
if which == "7":
    protocol.register(dict(C, id="gs007-neurons-a-task-needs",
        question="With a hard gate (a switch that is exactly on or off) per task, so that a question runs only the neurons its task needs, how many of the shared network's neurons does each bracket task need, and does gating remove the cost of the network being larger than the task alone?",
        hypothesis="Each bracket task needs most of the neurons of the one grown shared network (at least 70 percent for B3 and B4), so gating removes little: the per-question compute of B4 in the gated shared network stays at least 1.2 times that of its separate network.",
        prediction={"all": [{"measure": "need_frac_b3", "arm": "all1", "is": ">", "value": 0.7},
                            {"measure": "need_frac_b4", "arm": "all1", "is": ">", "value": 0.7},
                            {"measure": "gated_b4_cost_over_sep", "arm": "all1", "is": ">", "value": 1.2}]},
        arms={"all1": ARMS_ALL["all1"]}, command=CMD + "(gate estimate: neurons switched off one at a time, kept off if the task stays right on every question)", script="growing_networks/work/growshared/reports.py"))
C2 = dict(C, seeds=list(range(800, 810)), notes=C["notes"] + " ROUND TWO: after gs001 to gs007 the tuning showed the separate networks improve a lot when neurons are added in larger steps (24 at a time, 0.52 of fresh_w on the tuning seeds, against 0.80 at 8 at a time). So each arm (sep_g, grp, all1) now has its OWN settings (learning rate, neurons added per stall, how often and how strongly old tasks are practised) chosen per family on tuning seeds 600-607 from one shared grid (settings_r2.json, choose2.py), and the test seeds are new (800-809).")
if which == "8":
    protocol.register(dict(C2, id="gs008-each-side-tuned-bracket",
        question="On the four bracket tasks, when separate networks and shared networks EACH get their own tuned growth step and learning rate, does a shared network (one network for all four, or groups chosen by a reuse check) cost less than the separate networks?",
        hypothesis="No for one network (it costs at least 1.8 times the tuned separate networks), and roughly even for groups (between 0.8 and 1.15 times): sharing saves steps on B3, but a bigger network per step and practice on old tasks take the saving back. Separate networks are now at least 30 percent cheaper than finding N4's figure.",
        prediction={"all": [{"measure": "ratio_fresh", "arm": "all1", "is": ">", "than_arm": "sep_g", "times": 1.8},
                            {"measure": "ratio_fresh", "arm": "grp", "is": ">", "than_arm": "sep_g", "times": 0.8},
                            {"measure": "ratio_fresh", "arm": "grp", "is": "<", "than_arm": "sep_g", "times": 1.15},
                            {"measure": "ratio_fresh", "arm": "sep_g", "is": "<", "value": 0.7},
                            {"measure": "b3_steps", "arm": "grp", "is": "<", "than_arm": "sep_g", "times": 0.8},
                            {"measure": "all_right", "arm": "all1", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "all_right", "arm": "grp", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "all_right", "arm": "sep_g", "is": ">=", "value": 1.0, "stat": "min"}]},
        arms={k: ARMS_ALL[k] for k in ("fresh_w", "sep_g", "all1", "grp")}, command=CMD.replace("nested 700,701,...,709 rows_final_nested.json fresh_w,fixed,sep_g,all1,grp,...", "nested 800,...,809 rows_final2_nested.json fresh_w,sep_g,all1,grp") + "(round-two settings: final.py ... 2)", script="growing_networks/work/growshared/final.py"))
if which == "9":
    protocol.register(dict(C2, id="gs009-each-side-tuned-ladder",
        question="On the whole 16-task ladder, when separate networks and shared networks each get their own tuned settings, does a shared network cost less than the separate networks, with every task right?",
        hypothesis="No: groups are within 0.9 to 1.3 times the tuned separate networks and one network for all 16 tasks costs at least twice as much, because the ladder's bill is B2, B3 and B4 and the small tasks (private answer nodes) cannot be checked for reuse.",
        prediction={"all": [{"measure": "ratio_fresh", "arm": "grp", "is": ">", "than_arm": "sep_g", "times": 0.9},
                            {"measure": "ratio_fresh", "arm": "grp", "is": "<", "than_arm": "sep_g", "times": 1.3},
                            {"measure": "ratio_fresh", "arm": "all1", "is": ">", "than_arm": "sep_g", "times": 2.0},
                            {"measure": "all_right", "arm": "all1", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "all_right", "arm": "grp", "is": ">=", "value": 1.0, "stat": "min"},
                            {"measure": "all_right", "arm": "sep_g", "is": ">=", "value": 1.0, "stat": "min"}]},
        tasks=["copy", "not", "and", "or", "same", "different", "expr3", "equal", "less", "one_more", "add", "calc", "B1", "B2", "B3", "B4"],
        arms={k: ARMS_ALL[k] for k in ("fresh_w", "sep_g", "all1", "grp")}, command=CMD.replace("nested 700,701,...,709 rows_final_nested.json fresh_w,fixed,sep_g,all1,grp,...", "ladder 800,...,809 rows_final2_ladder.json fresh_w,sep_g,all1,grp") + "(round-two settings: final.py ... 2)", script="growing_networks/work/growshared/final.py"))
print("registered", which)
