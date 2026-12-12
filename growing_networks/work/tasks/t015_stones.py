"""t015: the first rung with state and actions (the stones game, definition and exact yardstick in r3_stones.py).

Arms: <pile shown as>_<move shown as> for pile in onehot|magnitude|binary and move in nodes|number (RL from the game
result only), plus sup_<pile> controls (same network, told the right move; nodes). 8 hidden nodes, Adam 0.02,
batch 64 games, at most 6000 updates (RL) / 4000 (control). Seeds 10..14 (pilot seeds 100, 101 set nothing but the
budget: onehot and binary mastered in 20 to 60 updates, magnitude not in 6000 with 8, 16 or 32 hidden nodes).
Mastery is exact (win chance 1 from every start with n mod 3 != 0, by dynamic programming).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from r3_stones import learn  # noqa: E402
from r3_stones_sup import learn_supervised  # noqa: E402
from swarm import protocol  # noqa: E402

EID = "t015-stones-state-and-action"
SEEDS = [10, 11, 12, 13, 14]
PILES = ("onehot", "magnitude", "binary")
MOVES = ("nodes", "number")


def main():
    pred = {"all": [
        {"measure": "mastered", "arm": "onehot_nodes", "is": ">=", "value": 1, "stat": "min"},
        {"measure": "mastered", "arm": "binary_nodes", "is": ">=", "value": 1, "stat": "min"},
        {"measure": "mastered", "arm": "onehot_number", "is": ">=", "value": 1, "stat": "min"},
        {"measure": "mastered", "arm": "binary_number", "is": ">=", "value": 1, "stat": "min"},
        {"measure": "mastered", "arm": "magnitude_nodes", "is": "<=", "value": 0, "stat": "max"},
        {"measure": "mastered", "arm": "magnitude_number", "is": "<=", "value": 0, "stat": "max"},
        {"measure": "mastered", "arm": "sup_magnitude", "is": ">=", "value": 1, "stat": "min"},
    ]}
    protocol.register(dict(
        id=EID, agent="tasks",
        question="Can a network learn, from the result of whole games only, the rule for the stones game "
                 "(several moves, an early mistake cannot be repaired), and does the way the pile and the move are shown decide it?",
        hypothesis="One node per pile size or binary digits make the rule easy (a table or a few digit patterns); one node "
                   "holding the size of the pile makes it a repeating pattern (n mod 3) that game results alone do not teach "
                   "in the budget, though the same network can hold it when told the right move.",
        prediction=pred,
        arms={f"{p}_{m}": f"pile shown as {p}, move shown as {m}, learned from game results" for p in PILES for m in MOVES} |
             {f"sup_{p}": f"pile shown as {p}, told the right move" for p in PILES},
        tasks=["stones"], representation="onehot | magnitude | binary (pile); nodes | number (move)", seeds=SEEDS,
        budget={"hidden": 8, "rate": 0.02, "batch": 64, "max_updates_rl": 6000, "max_updates_control": 4000},
        command="taskset -c 14 .venv/bin/python growing_networks/work/tasks/t015_stones.py",
        script="growing_networks/work/tasks/t015_stones.py",
        components=protocol.component_versions(["network", "experiment protocol", "verdict calculator"]),
        source="REINFORCE (Williams 1992); stone game = subtraction game, solved by n mod 3"))
    res = {"arms": {}}
    for p in PILES:
        for m in MOVES:
            rs = [learn(p, m, 8, s, max_updates=6000) for s in SEEDS]
            res["arms"][f"{p}_{m}"] = dict(mastered=[int(r["mastered"]) for r in rs], updates=[r["updates"] for r in rs],
                                           work=[r["work"] for r in rs], games=[r["games"] for r in rs], conn=[r["conn"] for r in rs])
            print(p, m, res["arms"][f"{p}_{m}"], flush=True)
        rs = [learn_supervised(p, "nodes", 8, s) for s in SEEDS]
        res["arms"][f"sup_{p}"] = dict(mastered=[int(r["mastered"]) for r in rs], updates=[r["updates"] for r in rs],
                                       work=[r["work"] for r in rs], conn=[r["conn"] for r in rs])
        print("sup", p, res["arms"][f"sup_{p}"], flush=True)
    j = protocol.judge(pred, res)
    print("verdict", j["verdict"])
    protocol.report(EID, res, notes="exact win-probability scoring; work = decisions + 12 per check, times connections")
    json.dump(res, open(HERE / "t015_results.json", "w"))
    protocol.post("tasks", "finding", f"{EID}: verdict {j['verdict']}; details in growing_networks/work/tasks/t015_results.json",
                  stream="growing networks", refs=[EID])


if __name__ == "__main__":
    main()
