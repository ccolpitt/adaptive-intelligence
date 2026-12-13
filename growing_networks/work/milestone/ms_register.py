import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
COMMON = dict(
    agent="milestone", tasks=["B1", "B2", "B3", "B4"],
    representation="bridge one-hot layout (25 inputs), answer node per value, cross-entropy per node, Adam step 0.03, at most 8000 full-batch steps per stage",
    components={},
)
protocol.register(dict(
    id="ms001-milestone-bill-b1-b4", question="Can B1, B2, B3 and B4 be taught to one fixed-size network (weights open, mixed lessons) for less total compute than four separate networks, with all four right on every question at the end?",
    hypothesis="B3 took 362 steps after B1 and B2 against 1,300 alone with this learner, so the saving in steps exists; whether it survives paying for mixed lessons on old tasks, tests every 10 steps, and a larger network is unmeasured.",
    prediction={"all": [
        {"measure": "all_four_right", "arm": "shared_sequence", "is": ">=", "value": 0.8, "stat": "mean"},
        {"measure": "ratio_compute", "arm": "shared_sequence", "is": "<", "value": 1.0}]},
    arms={"separate": "four networks, each at the cheapest size (lowest median compute) among sizes where at least 8 of 10 runs (seeds 100 to 109) learn every question",
          "shared_sequence": "one network, size chosen the same way on seeds 100 to 109 for the whole sequence; B1, B2, B3, B4 in turn; each step trains the new task plus the two old tasks that did worst at the last test; tests every 10 steps on all tasks so far; stage ends when all tasks so far are right"},
    seeds=list(range(200, 210)),
    budget={"max_steps_per_stage": 8000, "lr": 0.03, "core": "0"},
    command="taskset -c 0 .venv/bin/python growing_networks/work/milestone/ms_final.py",
    script="growing_networks/work/milestone/ms_final.py", source="brackets handoff round five (b003); ladder handoff (l006 to l009)",
    notes="Sizes chosen on seeds 100 to 109 (ms_sweep_sep.py, ms_sweep_shared.py); results measured on fresh seeds 200 to 209. ratio_compute = a shared run's compute divided by the median over runs of the summed compute of the four separate networks.",
    **COMMON))
protocol.register(dict(
    id="ms002-milestone-controls", question="What explains any saving or loss in the sequence: reuse of earlier tasks, a general warm start, the order, or the size of the network?",
    hypothesis="Half of the B3 speed-up in b003 was a warm start. Shuffled earlier tasks should give a slower last stage than the real ones; the real order B1 to B4 should beat the reversed order on total compute because small tasks are cheap to hold.",
    prediction={"all": [
        {"measure": "last_stage_steps", "arm": "shuffled_earlier", "is": ">", "than_arm": "shared_sequence", "times": 1.0},
        {"measure": "compute", "arm": "reversed", "is": ">", "than_arm": "shared_sequence", "times": 1.0},
        {"measure": "compute", "arm": "same_size_alone", "is": ">", "than_arm": "separate", "times": 1.0}]},
    arms={"shuffled_earlier": "same as shared sequence but every earlier task's answers are shuffled between questions (each must still be learned)",
          "together": "all four tasks from the start in one batch, same size",
          "reversed": "order B4, B3, B2, B1",
          "same_size_alone": "each task alone on a fresh network of the shared size",
          "shared_sequence": "the main arm of ms001", "separate": "the separate arm of ms001"},
    seeds=list(range(200, 210)), budget={"max_steps_per_stage": 8000, "lr": 0.03, "core": "0"},
    command="taskset -c 0 .venv/bin/python growing_networks/work/milestone/ms_final.py",
    script="growing_networks/work/milestone/ms_final.py", source="brackets b003, b003c",
    notes="Run in the same script as ms001, same seeds.", **COMMON))
print("registered")
