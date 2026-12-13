"""Language 0.6 on network 0.3: cross-entropy as the loss, the gate as a set form, a delay on a new node's connections, stream tasks."""
import json
from pathlib import Path

import numpy as np

from growing_networks.core import representations as R, tasks
from growing_networks.work.language import gnlang
from growing_networks.work.language.gnlang import StreamTask

S = Path(__file__).parent / "strategies"


def same_as_last(length=4):
    streams = np.array([[1.0 if (s >> k) & 1 else -1.0 for k in range(length)] for s in range(2 ** length)])
    xs = streams.T[:, :, None]
    ys = np.zeros_like(xs)
    ys[1:] = np.where(xs[1:] == xs[:-1], 1.0, -1.0)
    mask = np.ones(xs.shape[:2], bool)
    mask[0] = False
    return StreamTask("same_as_last", xs, ys, mask)


def test_cross_entropy_is_the_loss_when_the_network_says_so():
    s = gnlang.load(S / "opt-gradient-descent.json")
    s2 = json.loads(json.dumps(s))
    s2["network"]["loss_function"] = "cross_entropy"
    a = gnlang.run(s, [tasks.SAME], R.SIGNED, 1, {"steps": 5})
    b = gnlang.run(s2, [tasks.SAME], R.SIGNED, 1, {"steps": 5})
    assert a["network"] != b["network"]                          # a different loss gives different weights
    # the loss the interpreter uses is the network's: the first measured loss equals the network's own cross-entropy
    run = gnlang.Run(s2, [tasks.SAME], R.SIGNED, 1, {"steps": 0})
    run.go()
    x, y = R.SIGNED.inputs(tasks.SAME), R.SIGNED.targets(tasks.SAME)
    assert run.measure("current")[0] == run.net.error_and_slopes(x, y, loss="cross_entropy")[0]


def test_a_gate_strategy_trains_gates_and_replays_exactly():
    s = gnlang.load(S / "core06-gate-adam-cross-entropy.json")
    two = [tasks.AND, tasks.OR]
    r = gnlang.run(s, two, R.SIGNED, 3, {"steps": 200})
    ops = {(t["op"], t.get("kind", "add")) for t in r["trace"]}
    assert ("add_connection", "gate") in ops and ("change_weight", "gate") in ops and ("set_activation", "add") in ops
    gates = r["network"]["gates"]
    assert gates and any(abs(g["weight"]) > 0.0 for g in gates)
    again = gnlang.replay(r)
    assert again.to_dict() == r["network"]
    first = gnlang.run(s, two, R.SIGNED, 3, {"steps": 1})
    assert r["final_scores"] and sum(r["final_scores"].values()) >= sum(first["final_scores"].values())


def test_a_stream_task_is_learned_through_a_delayed_connection_written_in_the_strategy():
    s = gnlang.load(S / "core06-memory-with-a-delay.json")
    task = same_as_last()
    learned = 0
    for seed in range(4):
        r = gnlang.run(s, [task], R.SIGNED, seed, {"steps": 1500})
        learned += int(all(v == 1.0 for v in r["final_scores"].values()))
        again = gnlang.replay(r)
        assert again.to_dict() == r["network"]
    assert learned >= 2
    delays = [t for t in r["trace"] if t["op"] == "add_connection" and t.get("delay")]
    assert delays and all(t["delay"] == 1 for t in delays)
    assert any(c.get("delay") == 1 for c in r["network"]["connections"])


def test_a_gate_and_an_ordinary_connection_between_the_same_nodes_are_different_items():
    a, b = gnlang.GatePair((1, 2)), (1, 2)
    assert a != b and b != a and a == gnlang.GatePair((1, 2)) and hash(a) != hash(b)
    assert len({a, b}) == 2


def test_mixed_lessons_with_open_weights_keep_six_tasks_at_a_fixed_size():
    """ow007's rule as a strategy: every step trains the newest task and the two older tasks with the lowest accuracy at the last test
    (tests every 10 steps), nothing is frozen, the network never grows (6 hidden nodes)."""
    s = gnlang.load(S / "core06-mixed-lessons-open-weights.json")
    for seed in (0, 1):
        r = gnlang.run(s, list(tasks.LADDER_V0[:6]), R.SIGNED, seed, {"steps": 1500})
        assert r["stop"] == "mastered" and all(v == 1.0 for v in r["final_scores"].values())
        assert r["hidden"] == 6 and not [t for t in r["trace"] if t["op"] in ("add_node", "remove_node") and t["step"] > 0]
        assert gnlang.replay(r).to_dict() == r["network"]
