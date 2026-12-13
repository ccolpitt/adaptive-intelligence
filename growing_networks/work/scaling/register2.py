import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
COMMON = dict(agent="scaling", representation="as sc001", components={}, tasks=["c_ops: different operations on the same two numbers, easy to hard, 4, 8 and 16 tasks"],
              budget={"max_steps_per_stage": 4000, "core": "1"}, source="sc001")
ARMS = {"base": "recipe of unrelated", "test_every25": "tests every 25 steps instead of 10", "test_every50": "tests every 50 steps",
        "test_q25": "each test uses a random quarter of an old task's questions; a full test confirms before a stage ends",
        "test_k4": "each test covers only the 4 old tasks not tested for longest plus any known slipped; full confirm at the end",
        "test_k4_q25": "both of the two above", "test_k4_every25": "k4 and every 25 steps",
        "les_none_init": "no lessons in the first ten steps; lessons only on tasks a test found slipped",
        "les_q25": "lessons on a random quarter of an old task's questions each step", "les_wrong": "lessons only on the questions the old task got wrong at its last full test",
        "les_n1": "lessons on one old task at a time instead of two", "les_n4": "lessons on up to four old tasks", "les_wrong_n1": "wrong questions only, one task"}
protocol.register(dict(COMMON, id="sc002-cheaper-tests-and-lessons", seeds=list(range(610, 620)),
    question="Do cheaper tests (sampled, rarer, fewer tasks) or cheaper lessons (fewer questions, only wrong ones) cut the cost of 16 different operations on one network, with every task still right?",
    hypothesis="Tests are only about one eighth of the bill at 16 tasks (sc001), so cheaper tests cannot cut the total by more than about a tenth. Lessons are the larger term (more than half), so lessons on only the questions an old task now gets wrong should cut the total by at least a fifth, as long as every old task is still found and repaired.",
    prediction={"all": [
        {"measure": "compute", "arm": "test_k4_every25_16", "is": ">", "than_arm": "base_16", "times": 0.8},
        {"measure": "compute", "arm": "les_wrong_16", "is": "<", "than_arm": "base_16", "times": 0.8},
        {"measure": "all_right", "arm": "les_wrong_16", "is": ">=", "value": 0.9, "stat": "mean"}]},
    arms={**{a: v for a, v in ARMS.items()}, "_16": "each arm is reported at 4, 8 and 16 tasks as <arm>_<n>"},
    command="cd growing_networks/work/scaling && sh chain_b.sh && python rep2.py", script="growing_networks/work/scaling/sc.py",
    notes="Shared size and step size are those unrelated tuned for the baseline at each number of tasks (not retuned per arm; a limit). Fresh seeds 610-619. Success means all tasks fully right at the end."))
print("ok")
