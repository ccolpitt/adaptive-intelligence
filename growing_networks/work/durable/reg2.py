"""Registers dp008 and dp009. Usage: .venv/bin/python growing_networks/work/durable/reg2.py <id>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol
comp = protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"])
PRE = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore growing_networks/work/durable/run_self.py"
def gt(m, arm, other, times=1.0, op="<"):
    return {"measure": m, "arm": arm, "is": op, "than_arm": other, "times": times}
def val(m, arm, v, op, stat="median"):
    return {"measure": m, "arm": arm, "is": op, "value": v, "stat": stat}
ARMS = {"base": "start with few neurons; add 4 when the summed loss of open tasks has not fallen 5 percent in a fixed window of 30 steps (round eleven)",
        "selfwin": "'stuck' is measured by the learner: every open task has had 8 visits since it was opened or since the last addition and none has lost 5 percent of its loss between the older 4 visits and the newer 4; adds 4",
        "selfgrow": "base's window, but the number of neurons added is the number of open tasks (one per task still not learned)",
        "selfboth": "both replacements"}
HYP = ("dp007 (ladder, 5 starts): the stall window and the number of neurons per addition move exposures most (window 15 or 60: exposures 0.81 and 1.45 times base; 2 or 8 neurons: 1.30 and 0.82), the step size moves work (0.01: 1.41). "
       "Replacing the window by the learner's own stall test and the 4 by the count of open tasks removes two hand-set numbers. Pilot on seeds 12190 to 12192 (ladder, 8 start neurons): work (billion) base 0.86, 0.94, 0.83; selfwin 0.99, 1.06, 1.01 with about 1.7 times the exposures; "
       "selfgrow 0.80, 0.85, 0.80 with 0.75 times the exposures; selfboth 1.03, 1.04, 0.96. I expect selfgrow to be as good as base or better, selfwin to cost more (a stall test over 8 visits of every open task waits longer), and selfboth to stay within 1.3 times base's work with every task learned.")
REC = {
 "dp008-self-measured-growth-ladder": dict(
    question="On the ladder (start 8 neurons), is a learner whose stall test and number of added neurons are measured by itself as good as the learner with a fixed window of 30 steps and 4 neurons per addition?",
    hypothesis=HYP,
    prediction={"all": [gt("work", "selfgrow", "base", 1.05), gt("expo", "selfgrow", "base", 0.9), gt("work", "selfboth", "base", 1.3), val("solved", "selfboth", 1, ">=", "min"), val("solved", "selfgrow", 1, ">=", "min"), gt("expo", "selfwin", "base", 1.0, ">")]},
    arms=ARMS, seeds=list(range(12160, 12170)), command=PRE + " growing_networks/work/durable/dp008.json ladder 8 12160-12169",
    notes="expo = question showings in steps that changed the network, all tasks. Pilot seeds were 12190-12192."),
 "dp009-self-measured-growth-bank": dict(
    question="The same comparison on the 24 bank tasks (start 16 neurons).",
    hypothesis=HYP + " No pilot on the bank.",
    prediction={"all": [gt("work", "selfgrow", "base", 1.1), gt("work", "selfboth", "base", 1.3), val("solved", "selfboth", 1, ">=", "min"), val("solved", "selfgrow", 1, ">=", "min")]},
    arms=ARMS, seeds=list(range(12160, 12170)), command=PRE + " growing_networks/work/durable/dp009.json bank 16 12160-12169",
    notes="Tasks as dp005."),
}
i = sys.argv[1]
protocol.register(dict(id=i, agent="durable", tasks=["ladder" if "ladder" in i else "bank order C, first 24"], representation="binary (3 nodes per number, +1/-1 digits)",
    budget={"lr": 0.02, "core": 1, "cap_steps": 30000}, components=comp, script="growing_networks/work/durable/dp.py", **REC[i]))
print("registered", i)
