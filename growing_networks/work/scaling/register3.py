import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
COMMON = dict(agent="scaling", representation="as sc001", components={}, tasks=["c_ops: different operations on the same two numbers, easy to hard, 4, 8 and 16 tasks"],
              budget={"max_steps_per_stage": 4000, "core": "1"}, source="sc001, sc002")
protocol.register(dict(COMMON, id="sc003-less-damage", seeds=list(range(620, 630)),
    question="Do larger networks, ReLU neurons, a penalty on moving weights old tasks rely on, or a smaller step on those weights make old tasks slip less often, and does that lower the bill at 16 tasks?",
    hypothesis="Old tasks slip because every new task moves the same weights. A network twice as large spreads the tasks over more weights and should halve the number of slips; the cost per step then doubles, so the bill falls only if the number of steps falls by more than half. Slowing the step on important weights (importance = squared gradient of the old tasks' loss, per question) should cut slips by at least a third.",
    prediction={"all": [
        {"measure": "slips", "arm": "N_x2_16", "is": "<", "than_arm": "base_16", "times": 0.5},
        {"measure": "compute", "arm": "N_x2_16", "is": "<", "than_arm": "base_16", "times": 1.0},
        {"measure": "slips", "arm": "lrk100_16", "is": "<", "than_arm": "base_16", "times": 0.67}]},
    arms={"base": "recipe of unrelated", "relu": "ReLU instead of tanh", "N_x2": "twice the hidden neurons", "N_x3": "three times",
          "anchor1/10/100": "penalty strength times importance times squared distance from the weights at the end of the previous stage; cost of the penalty and of importance estimates is counted",
          "lrk10/100/1000": "step on a weight divided by 1 + k times its importance (importance = largest, over earlier tasks, of mean squared per-question gradient, scaled to 0..1)",
          "relu_les_wrong": "ReLU and lessons on wrong questions only", "lrk100_les_wrong": "step reduction 100 and lessons on wrong questions only"},
    command="cd growing_networks/work/scaling && sh chain_c.sh && python rep3.py", script="growing_networks/work/scaling/sc.py",
    notes="slips = times an old task that was fully right at one test was found not fully right at a later test, during stages of later tasks. Sizes and step sizes as tuned for the baseline (the larger network arms scale only the size). Seeds 620-629."))
print("ok")
