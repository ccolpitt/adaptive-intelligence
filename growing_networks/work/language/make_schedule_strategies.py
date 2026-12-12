"""The eight named schedules of sched_harness.py, with the network rule of that harness, written as strategies (language 0.4).
Writes strategies/sched-*.json. The network rule: one output per task wired to every input and hidden node at its arrival
(normal(0,0.3)); one gradient step (rate 0.5) on the weighted errors of the practised tasks; when the total error of
all tasks so far has not fallen 1% over 50 steps and some task is not mastered and fewer than 6 hidden nodes, add a hidden
node (inputs normal(0,1), one output normal(0,0.5) to the task with the largest error); stop when all tasks are mastered
or 600 steps after the last arrival."""
import json
from pathlib import Path
D = Path(__file__).parent / "strategies"
CAP, FINAL, WIN, DROP, HMAX = 400, 600, 50, 0.01, 6

def mix(*pairs):
    return {"mix": [[r, w] for r, w in pairs]}

def gd(m):
    by = {"times": [-0.5, {"slope": m}]}
    return [{"apply": {"kernel": "gd_c", "over": "existing"}}, {"apply": {"kernel": "gd_n", "over": "computing"}}]

def kernels(m):
    return {"gd_c": {"item": "connection", "do": [{"change_weight": {"by": {"times": [-0.5, {"slope": m}]}}}]},
            "gd_n": {"item": "node", "do": [{"change_bias": {"by": {"times": [-0.5, {"slope": m}]}}}]}}

def build(name, practice, intro, extra_kernels=None):
    """practice: list of (condition, mix) pairs, one of which fires each step."""
    kern = {}
    rules = [
        {"when": {"all": [{"==": [{"tasks_left": 0}, 0]}, {"mastered": "seen"}]}, "do": [{"stop": "mastered"}]},
        {"when": {"all": [{"==": [{"tasks_left": 0}, 0]}, {">=": [{"steps_on_task": 0}, FINAL]}]}, "do": [{"stop": "tail"}]},
        {"when": {"all": [{">": [{"tasks_left": 0}, 0]}, intro]},
         "do": [{"introduce_next_task": {}},
                {"add_connection": {"on": {"pairs": {"from": {"union": ["inputs", "hidden"]}, "to": {"outputs_of": "newest"}}},
                                    "strength": {"normal": 0.3}}}, {"again": True}]},
        {"when": {"all": [{"stalled": {"window": WIN + 1, "drop": DROP}}, {"not": {"mastered": "seen"}},
                          {"<": [{"size": "hidden"}, HMAX]}]},
         "do": [{"add_node": {"connect_from": "inputs", "connect_to": {"outputs_of": "highest_error"}, "strength": {"normal": 1.0}}},
                {"again": True}]}]
    # the node's output strength is N(0,0.5), not N(0,1): written with its own add below
    rules[3]["do"] = [{"add_node": {"connect_from": "inputs", "strength": {"normal": 1.0}}},
                      {"add_connection": {"on": {"pairs": {"from": "newest_hidden", "to": {"outputs_of": "highest_error"}}}, "strength": {"normal": 0.5}}},
                      {"again": True}]
    for i, (cond, m) in enumerate(practice):
        k = f"gd{i}"
        kern[f"{k}_c"] = {"item": "connection", "do": [{"change_weight": {"by": {"times": [-0.5, {"slope": m}]}}}]}
        kern[f"{k}_n"] = {"item": "node", "do": [{"change_bias": {"by": {"times": [-0.5, {"slope": m}]}}}]}
        rules.append({"when": cond, "do": [{"apply": {"kernel": f"{k}_c", "over": "existing"}},
                                           {"apply": {"kernel": f"{k}_n", "over": "computing"}}, {"end_step": True}]})
    return {"language": "0.4", "name": name, "network": {"layout": "per_task_outputs", "hidden_squash": "tanh"}, "watch": "seen",
            "setup": [{"when": "always", "do": [{"add_connection": {"on": {"pairs": {"from": "inputs", "to": {"outputs_of": "newest"}}},
                                                                    "strength": {"normal": 0.3}}}]}],
            "kernels": kern, "rules": rules}

newest_ok = {"any": [{"mastered": "newest"}, {">=": [{"steps_on_task": 0}, CAP]}]}
ALWAYS = "always"
NONE_SLIPPED = {"==": [{"n_tasks": "slipped_ever"}, 0]}
SOME_SLIPPED = {">": [{"n_tasks": "slipped_ever"}, 0]}
S = {
 "seq_pure": build("seq_pure", [(ALWAYS, mix(("newest", 1.0)))], newest_ok),
 "seq_mix_0.25": build("seq_mix_0.25", [(ALWAYS, mix(("old", 0.25), ("newest", 1.0)))], newest_ok),
 "round_robin": build("round_robin", [(ALWAYS, mix(("seen", 1.0)))],
                      {"any": [{"mastered": "seen"}, {">=": [{"steps_on_task": 0}, CAP]}]}),
 "fixed_mix_P2": build("fixed_mix_P2", [({"not": {"every": 2}}, mix(("seen", 1.0))), ({"every": 2}, mix(("newest", 1.0)))], newest_ok),
 "fastest": build("fastest", [(ALWAYS, mix(("fastest", 1.0)))], newest_ok),
 "slipped_first": build("slipped_first", [(SOME_SLIPPED, mix(("lowest_slipped", 1.0))), (NONE_SLIPPED, mix(("newest", 1.0)))],
                        {"all": [NONE_SLIPPED, newest_ok]}),
 "stable_intro": build("stable_intro", [(ALWAYS, mix(("newest", 1.0), ("slipped_ever", 1.0)))],
                       {"any": [{"all": [{"mastered": "seen"}, {"mastered_for": {"task": "seen", "steps": 20}}]}, {">=": [{"steps_on_task": 0}, CAP]}]}),
 "unfinished_first": build("unfinished_first", [(ALWAYS, mix(("unmastered", 1.0)))], newest_ok),
}
if __name__ == "__main__":
    for k, v in S.items():
        (D / f"sched-{k}.json").write_text(json.dumps(v, indent=1))
    print(list(S))
