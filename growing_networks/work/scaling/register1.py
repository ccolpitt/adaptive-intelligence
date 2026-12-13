import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
COMMON = dict(agent="scaling", representation="as unrelated ur001: one-hot number slots plus one-hot task selector, brackets two-layer tanh network, Adam full batch, unrelated's compute ledger",
              components={}, tasks=["c_ops: add, sub, max, absdiff, ... on the same two numbers, easy to hard"],
              budget={"max_steps_per_stage": 4000, "core": "1"}, source="ur001, ur002 (finding L6)")
protocol.register(dict(COMMON, id="sc001-bill-taken-apart", seeds=list(range(600, 610)),
    question="For different operations on the same two numbers taught to one network (weights open), which part of the compute bill grows fastest from 4 to 16 tasks: training on the new task, lessons on old tasks, or tests of old tasks?",
    hypothesis="Lessons on old tasks are the largest part at 16 tasks, because every slip of an old task is repaired by extra training that also runs over a larger network; tests grow fastest in relative terms because every test covers every old task, so their total grows with the square of the number of tasks. The new task also needs many more steps in the shared network than alone (a slowdown of at least 3 times at task 16).",
    prediction={"all": [
        {"measure": "compute", "arm": "lessons_16", "is": ">", "than_arm": "new_task_16", "times": 1.2},
        {"measure": "compute", "arm": "tests_16", "is": ">", "than_arm": "tests_4", "times": 40.0},
        {"measure": "compute", "arm": "lessons_16", "is": ">", "than_arm": "lessons_4", "times": 20.0},
        {"measure": "step_slowdown", "arm": "stage16", "is": ">", "value": 3.0}]},
    arms={"new_task_n": "multiply-adds spent on training steps on the new task, summed over n stages (median over seeds)", "lessons_n": "multiply-adds spent on the questions of old tasks inside training steps",
          "tests_n": "multiply-adds spent on testing", "stage16": "steps the 16th task needs in the shared network divided by steps alone on a fresh network of the same size"},
    command="cd growing_networks/work/scaling && sh chain_a.sh && python bill1.py", script="growing_networks/work/scaling/sc.py",
    notes="Baseline recipe of unrelated (lessons on the last two old tasks for ten steps, then on slipped tasks only, tests every 10 steps on all questions). Sizes and step sizes as tuned by unrelated on seeds 100-103; measured on fresh seeds 600-609. Separate-network bill recomputed with unrelated's tuned sizes."))
print("ok")
