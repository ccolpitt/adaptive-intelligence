"""Registers f001 (prediction written before any f001 result exists; only a one-seed pilot of the old `experts` code, 24 tasks, seed 12500, was run first)."""
import json
from pathlib import Path
from flib import *
from swarm import protocol

pred = {"all": [
    {"measure": "all_right", "arm": "H128_K32", "is": ">=", "value": 1, "stat": "median"},
    {"measure": "all_right", "arm": "Hgrow_K64", "is": ">=", "value": 1, "stat": "median"},
    {"measure": "loop_cost", "arm": "H128_K64", "is": "<", "than_arm": "H128_K2", "times": 2.0},
    {"measure": "sse_ratio", "arm": "fit_H128_batch_cost", "is": "<", "value": 1.0},
    {"measure": "sse_ratio", "arm": "fit_Hgrow_single_cost", "is": ">", "value": 1.0},
    {"measure": "ratio_loop", "arm": "H128_K64", "is": ">", "value": 1.0},
    {"measure": "ratio_single", "arm": "H128_K64", "is": "<", "than_arm": "H128_K2"}]}
json.dump(pred, open(HERE / "f001_prediction.json", "w"))
protocol.register(dict(id="f001-growth-law", agent="frequency",
    question="As one network that switches parts of itself off from a written instruction learns 2, 4, 8, 16, 32 and 64 tasks, how does the expected cost to answer grow (like the number of tasks, like its logarithm, or level), and what do separate networks, one per task plus a chooser, cost when counted fairly?",
    hypothesis="Finding P3 (round eleven): a task uses about 8 of 128 neurons, and the same neurons serve several tasks, so the neuron loop per question should stay about level as tasks are added, not grow with their number (prediction: at most 2 times from 2 to 64 tasks). Setting up the instruction costs about CN*H multiplications (16 x number of neurons H), so with H fixed at 128 the cost per question over a batch of 256 questions asked in a row is nearly level and a logarithm fits it better than a straight line; with H growing as 4 times the tasks the cost of setting up one instruction per question grows in proportion to the tasks, and a straight line fits better. In the neuron loop the shared network is never cheaper than separate networks (ratio above 1, as in findings P1 to P4), but when one instruction is worked out afresh for each question, separate networks' chooser (15 x tasks multiplications) makes the ratio fall as tasks are added.",
    prediction=pred,
    arms={"H128": "128 neurons whatever the number of tasks", "Hgrow": "4 x tasks neurons, at least 16, at most 256"},
    tasks=["tasks drawn from a pool of 64 true tasks in 4 skills (product residue, sum residue, parity, bit count), 16 each, balanced over the skills; K = 2, 4, 8, 16, 32, 64"],
    representation="8 question bits +-1 and a 15-number instruction (4 for the skill, 11 for its parameters)",
    seeds=[12500, 12501, 12502, 12503, 12504, 12505], budget={"max_steps": 8000, "lr": 0.03, "lam": 0.01},
    command="taskset -c 5 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/frequency/f001_growth.py --dry --seeds 12590 --Ks 2,4,8",
    script="growing_networks/work/frequency/f001_growth.py", follows=["e001-switches-from-instruction"], components=protocol.component_versions([])))
print("registered")
