"""Registers f002 and f003 (predictions written before any result of either exists)."""
import json
from flib import *
from swarm import protocol
p2 = {"all": [
    {"measure": "loop_cost", "arm": "prop", "is": "<", "than_arm": "uniform", "times": 0.85},
    {"measure": "all_right", "arm": "prop", "is": ">=", "value": 1, "stat": "median"},
    {"measure": "open_bottom16", "arm": "prop", "is": ">", "than_arm": "uniform"},
    {"measure": "exposures_median", "arm": "prop", "is": "<", "than_arm": "uniform", "times": 2.0}]}
p3 = {"all": [
    {"measure": "end_over_start", "arm": "auto", "is": "<", "value": 0.85},
    {"measure": "end_over_start", "arm": "control", "is": ">", "value": 0.9},
    {"measure": "end_all_right", "arm": "auto", "is": ">=", "value": 1, "stat": "median"},
    {"measure": "end_loop_cost", "arm": "auto", "is": "<", "than_arm": "control", "times": 0.9}]}
json.dump(p2, open(HERE / "f002_prediction.json", "w")); json.dump(p3, open(HERE / "f003_prediction.json", "w"))
common = dict(agent="frequency", tasks=["32 tasks drawn from the pool of 64 true tasks (4 skills), balanced over the skills; task frequencies 1/rank^1.5 (the most frequent task is asked 181 times as often as the least), ranks given to tasks at random by the seed"],
    representation="8 question bits +-1 and a 15-number instruction", seeds=[12510, 12511, 12512, 12513, 12514, 12515], script="growing_networks/work/frequency/f23_uneven_stream.py",
    command="taskset -c 5 env OMP_NUM_THREADS=1 .venv/bin/python growing_networks/work/frequency/f23_uneven_stream.py --dry --seeds 12590 --K 16",
    follows=["f001-growth-law", "e001-switches-from-instruction"], components=protocol.component_versions([]))
protocol.register(dict(id="f002-uneven-frequencies",
    question="When tasks are asked at very unequal frequencies, does a cost on each open neuron that is larger for a task asked more often lower the expected cost to answer, with every task still right, and which tasks pay for it?",
    hypothesis="In round eleven the cost on open gates was the same for every task (lam 0.01), so every task closed to about 8 neurons whether asked often or never. The expected cost to answer is the sum over tasks of frequency times cost, so a cost per open neuron proportional to a task's frequency (lam_t = 0.01 x 32 x frequency, at least 0.0005) puts the pressure where it pays. Prediction: the neuron-loop cost expected over the frequencies falls to at most 0.85 of the uniform-cost network's, every task is still right (median over 6 starts), the rarest 16 tasks keep more open neurons than in the uniform network (they are the ones that pay), and tasks are learned within twice the exposures. Not tuned on any seed of this range; the old experts code was piloted on seed 12500 only.",
    prediction=p2, arms={"uniform": "same cost 0.01 per open neuron for every task", "sqrt": "cost 0.01 x (32 x frequency)^0.5", "prop": "cost 0.01 x (32 x frequency)^1"},
    budget={"max_steps": 8000, "lr": 0.03}, **common))
protocol.register(dict(id="f003-automate-with-experience",
    question="Can a rule inside the learner, working from a stream of questions drawn by frequency, notice which tasks are asked most and shorten their path (fewer neurons on), keeping every task right?",
    hypothesis="After learning all 32 tasks with the same cost for each, a learner that counts how often each task is asked (rule state), works out its own frequency estimate, and then fine-tunes with a cost on open neurons proportional to that estimate, tests every task on all 256 questions after each chunk and re-teaches any that slipped, will lower the expected neuron-loop cost to at most 0.85 of its starting value. A control that takes the same fine-tuning steps on the same stream with the same cost for every task will not (ratio above 0.9), so the fall comes from the frequency rule and not from extra training. Every task will be right at the end (median over 6 starts) and the automating learner will end at most 0.9 of the control's cost.",
    prediction=p3, arms={"auto": "cost on open neurons proportional to the learner's own frequency estimate", "control": "the same stream and steps, same cost for every task"},
    budget={"stream": "8 chunks x 4096 questions, 300 fine-tune steps per chunk, lr 0.01"}, **common))
print("registered")
