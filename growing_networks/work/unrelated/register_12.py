import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
COMMON = dict(agent="unrelated", representation="one-hot number slots (8 values) plus a one-hot task selector for the selector families; answer node per value, cross-entropy per node, Adam, full batch, at most 4000 steps per stage; learner is the brackets two-layer tanh network with milestone's ledger",
              components={}, seeds=list(range(200, 210)), budget={"max_steps_per_stage": 4000, "core": "1"})
protocol.register(dict(COMMON,
    id="ur001-relatedness-dial-four-tasks",
    question="At 4 tasks, is one network (weights open, lessons only on slipped tasks, tasks already right not trained) cheaper than four separate networks for each of: nested tasks, the same operation on different inputs, different operations on the same numbers, tasks of different skills, random tables?",
    hypothesis="Sharing paid in round six only because B2 to B4 contain B1 to B3 (nested). Where tasks share only the answer format and the input numbers, a shared network must be larger and each lesson on old tasks adds cost, so the ratio is above 1. Nested stays below 1. Random tables are the most expensive.",
    prediction={"all": [
        {"measure": "ratio_compute", "arm": "a_brackets", "is": "<", "value": 1.0},
        {"measure": "ratio_compute", "arm": "b_overlap", "is": ">", "value": 1.0},
        {"measure": "ratio_compute", "arm": "c_ops", "is": ">", "value": 1.0},
        {"measure": "ratio_compute", "arm": "d_skills", "is": ">", "value": 1.0},
        {"measure": "ratio_compute", "arm": "e_same_pair", "is": ">", "value": 1.0},
        {"measure": "ratio_compute", "arm": "c_ops", "is": "<", "than_arm": "e_same_pair", "times": 1.0}]},
    arms={"a_brackets": "B1..B4 (nested)", "b_disjoint": "sum of 2 numbers on 4 disjoint pairs of slots", "b_overlap": "sum on overlapping pairs (i,i+1)",
          "c_ops": "add, sub, max, absdiff on the same two numbers", "d_skills": "number relation, logic formula, bracket task, number relation",
          "e_same_pair": "4 random 8x8 tables on the same two numbers", "e_pairs": "4 random tables on different pairs"},
    tasks=["see arms"], command="taskset -c 1 .venv/bin/python growing_networks/work/unrelated/run_all.py",
    script="growing_networks/work/unrelated/run_fam.py", source="milestone ms001; brief round seven",
    notes="Separate networks get only each task's own input columns (no selector). Sizes and step size tuned for both sides on seeds 100-103 (shared: sizes 16-128 x lr 0.03,0.1; separate per task: 12-64 x lr 0.03,0.1), evaluated on seeds 200-209. ratio_compute = shared compute / separate summed compute, paired by seed. Order easy to hard by tuned separate compute, nested natural order."))
protocol.register(dict(COMMON,
    id="ur002-more-tasks",
    question="As tasks are added (2, 4, 8, 16) does the ratio fall (saving grows) or rise?",
    hypothesis="Where tasks share nothing but format, more tasks means more lessons on old tasks and a larger network, so the ratio rises with the number of tasks. B1-B4 type nesting is the only place a fall is expected.",
    prediction={"all": [
        {"measure": "ratio_compute", "arm": "c_ops_8", "is": ">", "than_arm": "c_ops_4", "times": 1.0},
        {"measure": "ratio_compute", "arm": "b_overlap_8", "is": ">", "than_arm": "b_overlap_4", "times": 1.0},
        {"measure": "ratio_compute", "arm": "e_pairs_8", "is": ">", "than_arm": "e_pairs_4", "times": 1.0},
        {"measure": "ratio_compute", "arm": "c_ops_16", "is": ">", "than_arm": "c_ops_4", "times": 1.0}]},
    arms={"c_ops_n": "n different operations on the same two numbers", "b_overlap_n": "sum on n overlapping pairs", "e_pairs_n": "n random tables on different pairs", "e_same_pair_n": "n random tables on the same pair"},
    tasks=["see arms"], command="taskset -c 1 .venv/bin/python growing_networks/work/unrelated/run_all.py",
    script="growing_networks/work/unrelated/run_fam.py", source="ur001", notes="As ur001; 16 tasks where the family has 16 members."))
print("ok")
