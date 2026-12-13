"""Registers the round-five experiments of `ladder` (run once per id). Usage: .venv/bin/python growing_networks/work/ladder/l6_register.py <id>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol
from growing_networks.work.ladder import l6core  # noqa
RUNGS = l6core.RUNGS
comp = protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"])
REC = {
 "l006-ce-climb": dict(
    question="What changes when the round-four climb (new hidden neurons read all earlier hidden neurons) is trained with cross-entropy instead of squared error?",
    hypothesis="Cross-entropy keeps pushing wrong-but-confident answers, so tasks stall less and need fewer hidden neurons. Refuted if the median number of hidden neurons at the end is not below 0.8 times round four's 99 (squared error, same rule, 7 runs), or if any task is lost.",
    prediction={"all": [{"measure": "hidden_end", "arm": "climb_ce", "is": "<", "value": 79},
                        {"measure": "tasks_kept", "arm": "climb_ce", "is": ">=", "value": 16, "stat": "min"}]},
    arms={"climb_ce": "climb:all:all with cross-entropy, 10 runs, seeds 200-209 (squared-error reference: round four l005, 99 hidden neurons)"},
    seeds=list(range(200, 210)),
    command="taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py 200,201,202,203,204,205,206,207,208,209 climb:all:all",
    notes="Seed 200 was run once (as a code test) before registering: 32 hidden neurons. Disclosed."),
 "l007-pilot-keep-best": dict(
    question="Can the 16-task ladder be climbed for less compute than 16 separate networks when each new task keeps, after a 300-step pilot, only the earlier neurons with the largest attribution?",
    hypothesis="Compute of the climb is dominated by each task reading every earlier neuron; cutting reads to the most attributable few lowers it. The rule is chosen on seeds 300-302 (lowest compute ratio among rules that keep all 16 tasks), then run on fresh seeds 200-209. Refuted if the median climb/alone compute ratio (work P) is not below 1.0.",
    prediction={"all": [{"measure": "ratio_P", "arm": "climb_best", "is": "<", "value": 1.0},
                        {"measure": "tasks_kept", "arm": "climb_best", "is": ">=", "value": 16, "stat": "min"}]},
    arms={"climb_best": "pilot-and-keep rule chosen on seeds 300-302", "climb_all": "round-four rule (read all) under cross-entropy",
          "alone": "16 networks, one task each, cross-entropy; the cheaper of flat and deep per run is the control"},
    seeds=list(range(200, 210)),
    command="taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py 200,...,209 climb:<head>:<hid> alone:flat alone:deep; then l6_collect.py",
    notes="Compute P as defined at the top of l6core.py."),
 "l008-shared-outputs-ladder": dict(
    question="Can the 16-task ladder be kept on ONE shared yes/no output node and ONE shared number output (14 nodes), each task named by a signed gate, and what does that do to hidden neurons and compute?",
    hypothesis="Shared outputs work on the ladder because a new task can always add its own hidden neurons, which only it gates on. The cost is more hidden neurons, because old neurons carry one fixed output weight each and a task can only scale or flip it. Refuted if any run loses a task, or if the shared network ends with 1.5 times or more the hidden neurons of the per-task-output climb.",
    prediction={"all": [{"measure": "tasks_kept", "arm": "shared_all", "is": ">=", "value": 16, "stat": "min"},
                        {"measure": "hidden_end", "arm": "shared_all", "is": "<", "than_arm": "climb_all", "times": 1.5}]},
    arms={"shared_all": "shared outputs + signed gate, new tasks read all earlier neurons (shared:all:all)", "climb_all": "answer nodes per task, read all earlier neurons (climb:all:all), cross-entropy"},
    seeds=list(range(200, 210)),
    command="taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_run.py 200,201,202,203,204,205,206,207,208,209 shared:all:all climb:all:all",
    notes="Seed 200 was run once as a code test before registering. The task is named by a free label (a learned gate row per task), not a structured instruction: the ladder's tasks have no shared parts to build one from."),
 "l009-bracket-common-core": dict(
    question="Of the hidden neurons the fourth bracket task (B4) depends on, how many does the third (B3) also depend on?",
    hypothesis="The bracket tasks compute the same small arithmetic, so a core of neurons serves all of them: at least half of the neurons B4 depends on are also depended on by B3. Refuted if the median share is below one half.",
    prediction={"all": [{"measure": "share_b4_also_b3", "arm": "climb_all", "is": ">=", "value": 0.5}]},
    arms={"climb_all": "the climb with cross-entropy, every task reads all earlier neurons; a neuron is depended on when setting it to zero makes at least one question of the task wrong (one neuron at a time)"},
    seeds=list(range(200, 205)),
    command="taskset -c 4 .venv/bin/python growing_networks/work/ladder/l6_overlap.py",
    notes="Single-neuron cuts understate dependence when neurons come in redundant pairs."),
}
i = sys.argv[1]
r = REC[i]
protocol.register(dict(id=i, agent="ladder", tasks=RUNGS, representation="binary (3 nodes per number, +1/-1 digits)",
    budget={"rate_small": 0.01, "rate_big": 0.004, "max_steps_small": 6000, "max_steps_big": 40000, "pilot_steps": 300, "core": 4},
    components=comp, script="growing_networks/work/ladder/l6core.py", **r))
print("registered", i)
