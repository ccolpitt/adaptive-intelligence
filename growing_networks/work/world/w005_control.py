"""w005 and w006: the control task (reach a target position and stop there), and new tasks in the same world.
Three learners, every start state, tries counted in real steps of the world:
  a_table       trial and error with no model: tabular Q-learning, -1 per step, random starts, epsilon-greedy (alpha 1, epsilon 0.1, tuned on seeds 100 to 105)
  b_predictor   watch random pushes (from random starts, 8 steps each), grow a predictor from nothing on what was watched, plan inside it by
                searching its 336 answers for the fewest steps to the goal, act in the real world. Watching is the tries; the schedule of
                watching sizes is 25 to 300 by 25, 350 to 600 by 50, 700 to 1200 by 100, and the first size at which every start is solved is reported.
  c_true_rules  plan with the true rules (best possible; zero tries)
Both learners are told, by a test in the world that is not counted as tries, when every start is solved (as in the Q-learning checks every 20 tries).
Compute counts multiply-adds: 4 per table update; for the predictor 3 per connection per training question per training step, plus 336 queries,
plus the planning sweeps; the bill of b adds every predictor trained along the schedule up to the size reported.
"""
from h import *
from wlib import *
from control import *
import numpy as np

DT = {t: distances(TRUE_NX, TASKS[t]) for t in TASKS}
ST = {t: starts_of(TASKS[t], DT[t]) for t in TASKS}
NEW = ("new1", "new2", "new3")
INF = None


def run_one(seed):
    a = {}; b = {}; c = {}
    for t in TASKS:
        r = qlearn(TASKS[t], ST[t], DT[t], seed, alpha=1.0, eps=0.1)
        key = "" if t == "base" else f"_{t}"
        a[f"tries{key}"] = r["tries_solved"]; a[f"tries_optimal{key}"] = r["tries_optimal"]; a[f"ops{key}"] = r["ops"]
    solved, opt, log = plan_learner(list(TASKS), ST, DT, seed)
    s0 = solved["base"]
    b["tries"] = s0["watch"] if s0 else None
    b["tries_optimal"] = opt["base"]["watch"] if opt["base"] else None
    b["hidden"] = s0["hidden"] if s0 else None
    b["distinct_questions"] = s0["distinct"] if s0 else None
    b["ops"] = s0["macs_cumulative"] if s0 else None
    b["ops_final_predictor_only"] = s0["macs_this"] if s0 else None
    for t in NEW:
        # extra watching beyond what the base task needed, with the same predictor; 0 when the predictor that solved the base task solves this one
        sn = solved[t]
        b[f"tries_{t}"] = None if (sn is None or s0 is None) else max(0, sn["watch"] - s0["watch"])
        b[f"watch_alone_{t}"] = sn["watch"] if sn else None
        b[f"solved_by_base_model_{t}"] = None
    # does the model that solved the base task solve each new task as it stands?
    if s0:
        row = next(l for l in log if l["W"] == s0["watch"])
        for t in NEW: b[f"solved_by_base_model_{t}"] = float(row[t][0])
    sweeps = []; distances(TRUE_NX, TASKS["base"], sweeps)
    c["tries"] = 0; c["ops"] = sweeps[-1] * 112 * 3 * 2
    return {"a_table": a, "b_predictor": b, "c_true_rules": c}


def table(results):
    A = results["arms"]
    for arm in A:
        print(arm, {m: med(v) for m, v in A[arm].items()})
        print("   max:", {m: max([x for x in v if x is not None] or [None]) for m, v in A[arm].items() if m.startswith("tries")})


EXP1 = dict(
    id="w005-predictor-needs-fewer-tries", representation="thermo inputs, number2 answers (predictor); state table (trial and error)",
    question="In the ball world, to reach position 11 and stop there from every start, how many real steps (tries) does a table learned by trial and error need, against a learner that first watches random pushes, learns a predictor, and plans inside it, against planning with the true rules; and what does each cost in compute?",
    hypothesis="Watching random pushes covers the 336 questions of the world much faster than reward-driven exploration reaches every state, and a good predictor makes planning free of further tries. The predictor learner needs under a quarter of the tries of the table, but spends far more compute, since a table update is a handful of operations.",
    prediction={"all": [
        {"measure": "tries", "arm": "b_predictor", "is": "<", "than_arm": "a_table", "times": 0.25},
        {"measure": "tries", "arm": "b_predictor", "is": "<", "value": 1e9, "stat": "max"},
        {"measure": "tries_optimal", "arm": "b_predictor", "is": "<", "than_arm": "a_table", "times": 0.5},
        {"measure": "ops", "arm": "b_predictor", "is": ">", "than_arm": "a_table", "times": 100.0},
        {"measure": "tries", "arm": "c_true_rules", "is": "<=", "value": 0, "stat": "max"},
    ]},
    arms={"a_table": "tabular Q-learning, no model", "b_predictor": "watch random pushes, grown predictor, plan inside it", "c_true_rules": "plan with the true rules"},
    tasks=["base: reach (11, stop) from every start"],
    budget={"max_try_steps_a": 60000, "max_watch_b": 1200, "episode_cap": 40, "starts": 111},
    source="Dyna-style and model-based planning in general; the table is the plain control. Tabular settings tuned on seeds 100 to 105 only.",
    notes="Tries to solve means the first count at which the greedy policy reaches the goal from every start; stopping is decided by a test in the world that is not counted for either learner. Watching is checked at the schedule sizes, tries of the table every 20 steps, so b is slightly coarser.")

EXP2 = dict(
    id="w006-new-task-same-world", representation="same as w005",
    question="After the predictor has been learned for one control task, how much new watching does each of three new tasks in the same world need (a new target, arriving with a given velocity, avoiding a forbidden position), against learning each from nothing by trial and error?",
    hypothesis="The world has not changed, so the same predictor plans the new tasks with no new tries wherever it already answers the questions the new plan uses; the table starts again from zero and needs about as many tries as for the first task.",
    prediction={"all": [
        {"measure": "tries_new1", "arm": "b_predictor", "is": "<", "than_arm": "a_table", "times": 0.1},
        {"measure": "tries_new2", "arm": "b_predictor", "is": "<", "than_arm": "a_table", "times": 0.1},
        {"measure": "tries_new3", "arm": "b_predictor", "is": "<", "than_arm": "a_table", "times": 0.1},
        {"measure": "tries_new1", "arm": "b_predictor", "is": "<=", "value": 0, "stat": "median"},
        {"measure": "tries_new2", "arm": "b_predictor", "is": "<=", "value": 0, "stat": "median"},
        {"measure": "tries_new3", "arm": "b_predictor", "is": "<=", "value": 0, "stat": "median"},
    ]},
    arms={"a_table": "tabular Q-learning from nothing on the new task", "b_predictor": "extra watching beyond the base task, same predictor re-used for planning"},
    tasks=["new1 target 4 and stop", "new2 reach 11 at speed +2", "new3 reach 11 and stop, never enter position 7"],
    budget={"as w005": True},
    source="as w005",
    notes="Same runs as w005. Starts for each new task are the states from which the true rules can reach it.")

if __name__ == "__main__":
    main([EXP1, EXP2], run_one, table)
