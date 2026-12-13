import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
COMMON = dict(agent="scaling", representation="as sc001", components={}, tasks=["c_ops: different operations on the same two numbers, easy to hard, 4, 8 and 16 tasks"],
              budget={"max_steps_per_stage": 4000, "core": "1"}, source="sc001, sc002 (lessons on four old tasks cost 0.85 of base; fewer lessons cost more)")
protocol.register(dict(COMMON, id="sc004-wider-replay", seeds=list(range(630, 640)),
    question="In sc002 more lessons per step was cheaper and fewer was dearer. Does a broader or constant-size lesson (all old tasks, eight old tasks, or a fixed pool of 64, 128 or 256 questions drawn from all old tasks together each step) lower the 16-task bill, and does the cost of the last stage stop rising?",
    hypothesis="Training the new task together with a wide sample of all old tasks prevents most slips, so a stage needs about as many steps as the task alone (about 100). Each step then costs more, but fewer steps are needed. A fixed-size pool of 128 questions gives a stage cost that does not grow with the number of old tasks except through the network size.",
    prediction={"all": [
        {"measure": "compute", "arm": "pool128_16", "is": "<", "than_arm": "base_16", "times": 0.6},
        {"measure": "compute", "arm": "les_n8_16", "is": "<", "than_arm": "base_16", "times": 1.0},
        {"measure": "all_right", "arm": "pool128_16", "is": ">=", "value": 0.9, "stat": "mean"},
        {"measure": "last_stage_steps", "arm": "pool128_16", "is": "<", "value": 300}]},
    arms={"les_n8": "lessons on up to 8 slipped old tasks", "les_all": "lessons on all old tasks every step", "les_all_lazy": "lessons on all slipped old tasks",
          "pool64/128/256": "each step, the new task plus a fresh random sample of that many questions from all old tasks together, from the first step",
          "pool128_k4": "pool128 with tests on the 4 longest-untested old tasks", "pool128_k4_q25": "and a quarter of each tested task's questions", "les_n4_k4": "four old tasks, rotating tests", "les_n8_k4": "eight old tasks, rotating tests", "les_all_k4": "all old tasks, rotating tests"},
    command="cd growing_networks/work/scaling && sh chain_d.sh && python rep2.py sc004-wider-replay 630 640", script="growing_networks/work/scaling/sc2.py",
    notes="Size and step size as tuned for the baseline. Seeds 630-639. last_stage_steps = steps used by the 16th task in the shared network."))
print("ok")
