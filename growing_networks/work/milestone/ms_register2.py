import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
COMMON = dict(agent="milestone", tasks=["B1", "B2", "B3", "B4"], components={}, seeds=list(range(200, 210)),
              representation="bridge one-hot layout, cross-entropy, Adam 0.03, at most 8000 steps per stage",
              budget={"max_steps_per_stage": 8000, "shared_size": 44, "core": "0"},
              command="taskset -c 0 .venv/bin/python growing_networks/work/milestone/ms_extra.py",
              script="growing_networks/work/milestone/ms_extra.py", source="ms001 table: old-task lessons are about half of the B4 stage")
protocol.register(dict(
    id="ms003-cheaper-lessons", question="Does training old tasks only when a test shows they slipped (instead of the two worst old tasks at every step) cut the shared network's total compute without losing a task?",
    hypothesis="In the ms001 sequence the old-task lessons cost 0.63e9 of the 1.2e9 spent on B4 and about 45 percent of the whole bill. Old tasks rarely slip, so lessons only on slipped tasks should cut total compute by more than 15 percent.",
    prediction={"all": [
        {"measure": "all_four_right", "arm": "lazy", "is": ">=", "value": 0.8, "stat": "mean"},
        {"measure": "compute", "arm": "lazy", "is": "<", "than_arm": "shared_sequence", "times": 0.85}]},
    arms={"lazy": "lessons on an old task only when its last test was below fully right", "shared_sequence": "ms001 main arm (two worst old tasks at every step)",
          "lazy_old1": "lazy and at most one old task", "lazy_test25": "lazy and tests every 25 steps", "old1": "one worst old task, always", "test25": "tests every 25 steps",
          "lazy_lrx2": "lazy and step size doubled for stages after the first"},
    notes="Same seeds as ms001, so the comparison to shared_sequence is paired. Variants beyond lazy are exploratory and reported as such.", **COMMON))
protocol.register(dict(
    id="ms004-warm-start-versus-reuse", question="Is the shorter B4 stage after B1 to B3 a general warm start, or does it come from the earlier tasks being real?",
    hypothesis="b003c found half of the B3 saving came from a general warm start. Pretraining on B1 to B3 with shuffled answers should give B4 a faster start than a fresh network of the same size, but a slower one than real B1 to B3.",
    prediction={"all": [
        {"measure": "steps", "arm": "warm_shuffled", "is": "<", "than_arm": "alone_sharedsize|B4", "times": 1.0},
        {"measure": "steps", "arm": "warm_real", "is": "<", "than_arm": "warm_shuffled", "times": 1.0}]},
    arms={"warm_shuffled": "pretrain on B1, B2, B3 together with each task's answers shuffled across questions (at most 3000 steps), then B4 alone",
          "warm_real": "same pretraining with real answers, then B4 alone", "alone_sharedsize|B4": "B4 on a fresh network of the same size (ms001 control)"},
    notes="Steps and compute of the B4 stage only; the pretraining cost is recorded separately (pre_compute).", **COMMON))
print("ok")
