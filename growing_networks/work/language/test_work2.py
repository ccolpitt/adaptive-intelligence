"""Compute (multiplications and additions actually performed) and memory (work2.py). Run:
    PYTHONPATH=. taskset -c 12 .venv/bin/python -m pytest growing_networks/work/language/test_work2.py -q
"""
import numpy as np
from growing_networks.core import representations as R, tasks
from growing_networks.core.network import Network
from growing_networks.work.language import gnlang, work2


def small(act="tanh"):
    net = Network(2, 1, hidden_squash=act, output_squash="tanh")
    h1 = net.add_node(0.1)
    h2 = net.add_node(-0.2)
    for s in net.input_ids:
        net.add_connection(s, h1, 0.5)
        net.add_connection(s, h2, -0.3)
    net.add_connection(h1, h2, 0.7)                     # a hidden node reading a hidden node
    for h in (h1, h2):
        net.add_connection(h, net.output_ids[0], 0.4)
    return net


def acts(net, x, silence=()):
    net.run(x, silence=silence)
    return net._act


def brute_forward(net, x):
    """Count by explicit loops, question by question."""
    a = acts(net, x)
    m = ad = 0
    for q in range(a.shape[0]):
        for j, kd in enumerate(net.kind):
            if kd == "in":
                continue
            ad += 1                                     # bias
            for i in range(j):
                if net.exists[i, j] and a[q, i] != 0:
                    m += 1
                    ad += 1
    return m, ad


def test_forward_count_equals_a_loop_count():
    net = small()
    x = np.array([[1, -1], [1, 1], [-1, -1], [0, 1.0]])
    assert work2.forward_cost(net, acts(net, x)) == brute_forward(net, x)


def test_a_zero_input_costs_nothing_downstream():
    net = small()
    full = work2.forward_cost(net, acts(net, np.array([[1.0, 1.0]])))
    half = work2.forward_cost(net, acts(net, np.array([[1.0, 0.0]])))
    assert half[0] == full[0] - 2                       # the second input's two connections are not multiplied


def test_a_node_switched_off_costs_nothing():
    net = small()
    a = acts(net, np.array([[1.0, 1.0]]), silence=[2])
    on = work2.forward_cost(net, a)
    off = work2.forward_cost(net, a, off=(2,))
    assert off[0] < on[0] and off[1] < on[1]


def test_relu_zero_activation_costs_nothing_downstream_and_in_backward():
    net = small("relu")
    net.bias[:] = 0
    a = acts(net, np.array([[-1.0, -1.0]]))             # first hidden relu is exactly 0 (the second is 0.6)
    f = work2.forward_cost(net, a)
    assert f[0] == 5                                    # 4 input connections and h2 -> out; h1 is exactly 0, so h1 -> h2 and h1 -> out cost nothing
    b = work2.backward_cost(net, a, np.array([[1.0]]))
    net2 = small("relu")
    net2.bias[:] = 0
    net2.bias[2] = 2.0                                  # now the first hidden node is on
    a2 = acts(net2, np.array([[-1.0, -1.0]]))
    assert work2.forward_cost(net2, a2)[0] > f[0]
    assert work2.backward_cost(net2, a2, np.array([[1.0]]))[0] > b[0]


def test_memory_counts_weights_biases_and_rule_state():
    net = small()
    m = work2.memory_cost(net, rule_state=7)
    assert m["weights"] == 7 and m["biases"] == 3 and m["rule_state"] == 7 and m["total"] == 17


def test_interpreter_reports_compute_and_memory_and_keeps_old_work():
    from pathlib import Path
    s = gnlang.load(Path(gnlang.__file__).parent / "strategies" / "opt-adam.json")
    a = gnlang.run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 20})
    b = gnlang.run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 20, "count": False})
    assert a["compute"] > 0 and b["compute"] == 0
    assert a["work"] == b["work"] == a["work_connection_uses"] and a["network"] == b["network"]
    assert a["memory"]["rule_state"] == 2 * (a["connections"] + 4)       # m and v per connection and per bias
    assert a["compute_forward"] > 0 and a["compute_backward"] > 0


def test_old_interpreter_gives_the_same_old_work():
    import importlib.util
    import sys
    from pathlib import Path
    here = Path(gnlang.__file__).parent
    spec = importlib.util.spec_from_file_location("gnlang_v04", here / "gnlang_v04_backup.py")
    old = importlib.util.module_from_spec(spec)
    sys.modules["gnlang_v04"] = old
    spec.loader.exec_module(old)
    s = gnlang.load(here / "strategies" / "grow-when-stuck.json")
    a = gnlang.run(s, [tasks.SAME], R.SIGNED, 3, {"steps": 300})
    o = old.run(s, [tasks.SAME], R.SIGNED, 3, {"steps": 300})
    assert a["work"] == o["work"] and a["network"] == o["network"]


def test_update_arithmetic_is_counted_and_ranks_the_optimisers():
    from pathlib import Path
    here = Path(gnlang.__file__).parent
    got = {}
    for o in ("gradient-descent", "momentum", "rmsprop", "adam", "adamw", "sign-descent"):
        r = gnlang.run(gnlang.load(here / "strategies" / f"opt-{o}.json"), [tasks.SAME], R.SIGNED, 0, {"steps": 100})
        got[o] = r["compute_update"]
        assert r["compute"] == r["compute_forward"] + r["compute_backward"] + r["compute_update"]
    # gradient descent: per weight or bias per step, rate * slope (1 multiplication), then the plasticity multiplication and the addition
    assert got["gradient-descent"] == 15 * 3 * 100
    assert got["gradient-descent"] == got["sign-descent"] < got["momentum"] < got["rmsprop"] < got["adam"] < got["adamw"]
    assert work2.expr_ops({"plus": [1, {"times": [2, 3, {"div": [4, 5]}]}]}) == (3, 1)
