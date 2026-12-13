"""Proof that the growing-networks core does what it says.

Run from the repository root:  python -m pytest growing_networks/tests -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from growing_networks.core import evaluator, representations, tasks  # noqa: E402
from growing_networks.core.network import (Network, add_connected_node,  # noqa: E402
                                           connect_inputs_to_outputs)
from swarm import protocol  # noqa: E402


def small_net(seed=0, hidden=2):
    rng = np.random.default_rng(seed)
    net = Network(2, 1)
    connect_inputs_to_outputs(net, rng, 0.5)
    for _ in range(hidden):
        add_connected_node(net, rng, 0.5)
    net.bias[2:] = rng.normal(0, 0.3, net.n_nodes - 2)
    return net


def test_slopes_match_a_direct_measurement():
    """The slopes used by gradient descent must equal what you get by nudging
    each strength and measuring the error directly."""
    net = small_net(1)
    rep = representations.SIGNED
    x, y = rep.inputs(tasks.SAME), rep.targets(tasks.SAME)
    _, g_w, g_b = net.error_and_slopes(x, y)
    eps = 1e-6
    for i, j in zip(*np.nonzero(net.exists)):
        up, down = net.copy(), net.copy()
        up.weight[i, j] += eps
        down.weight[i, j] -= eps
        measured = (up.error_and_slopes(x, y)[0] - down.error_and_slopes(x, y)[0]) / (2 * eps)
        assert measured == pytest.approx(g_w[i, j], abs=1e-6)
    for j in range(net.n_inputs, net.n_nodes):
        up, down = net.copy(), net.copy()
        up.bias[j] += eps
        down.bias[j] -= eps
        measured = (up.error_and_slopes(x, y)[0] - down.error_and_slopes(x, y)[0]) / (2 * eps)
        assert measured == pytest.approx(g_b[j], abs=1e-6)


def test_an_unconnected_node_changes_nothing():
    net = small_net(2)
    x = representations.SIGNED.inputs(tasks.AND)
    before = net.run(x).copy()
    net.add_node()
    assert np.allclose(net.run(x), before)


def test_remove_node_takes_its_connections_and_keeps_ids_stable():
    net = small_net(3, hidden=2)
    first, second = net.hidden_ids
    n_before = net.n_connections
    net.remove_node(first)
    assert net.hidden_ids == [second]
    assert net.n_connections == n_before - 3      # two in, one out
    with pytest.raises(KeyError):
        net.index(first)


def test_connections_only_run_forward():
    net = Network(2, 1)
    h = net.add_node()
    out = net.output_ids[0]
    net.add_connection(0, h, 1.0)
    net.add_connection(h, out, 1.0)
    with pytest.raises(ValueError):
        net.add_connection(h, 0)          # into an input
    with pytest.raises(ValueError):
        net.add_connection(out, h)        # backwards
    with pytest.raises(ValueError):
        net.add_connection(0, h)          # already exists


def test_zero_plasticity_freezes_a_connection():
    net = small_net(4)
    rep = representations.SIGNED
    x, y = rep.inputs(tasks.SAME), rep.targets(tasks.SAME)
    src, dst, w0, _ = net.connections()[0]
    net.change_plasticity(-1.0, src=src, dst=dst)
    for _ in range(20):
        net.gradient_step(x, y, 0.5)
    i, j = net.index(src), net.index(dst)
    assert net.weight[i, j] == w0
    others = [c for c in net.connections() if (c[0], c[1]) != (src, dst)]
    assert any(abs(c[2]) > 1e-9 for c in others)


def test_gradient_descent_never_changes_the_shape():
    net = small_net(5)
    rep = representations.SIGNED
    x, y = rep.inputs(tasks.AND), rep.targets(tasks.AND)
    size = net.size()
    for _ in range(50):
        net.gradient_step(x, y, 0.5)
    assert net.size() == size
    assert net.op_counts["add_node"] == 2 and net.op_counts["remove_node"] == 0


def test_and_is_learnable_without_a_hidden_node_and_same_is_not():
    """The first fact the ladder rests on: 'and' needs no hidden node, 'same'
    cannot be done without one, and can be done with one."""
    rep = representations.SIGNED
    rng = np.random.default_rng(0)

    def train(task, hidden):
        net = Network(2, 1)
        connect_inputs_to_outputs(net, rng, 0.5)
        for _ in range(hidden):
            add_connected_node(net, rng, 0.5)
        x, y = rep.inputs(task), rep.targets(task)
        for _ in range(4000):
            net.gradient_step(x, y, 0.5)
        return evaluator.score(net, task, rep)

    assert train(tasks.AND, 0)["mastered"]
    assert not train(tasks.SAME, 0)["mastered"]
    assert any(train(tasks.SAME, 1)["mastered"] for _ in range(5))


def test_silencing_a_node_finds_where_a_skill_lives():
    rep = representations.SIGNED
    net = Network(2, 1)
    h = net.add_node(bias=0.0)
    net.add_connection(0, h, 5.0)
    net.add_connection(h, net.output_ids[0], 5.0)     # output copies input 0 through h
    idle = net.add_node()                              # connected to nothing
    copy_first = tasks.boolean_task("copy_first", 2, lambda a, b: a)
    assert evaluator.score(net, copy_first, rep)["mastered"]
    drop = evaluator.node_importance(net, copy_first, rep)
    assert drop[h] > 0 and drop[idle] == 0


def test_a_network_survives_saving_and_loading():
    net = small_net(6)
    again = Network.from_dict(json.loads(json.dumps(net.to_dict())))
    x = representations.SIGNED.inputs(tasks.OR)
    assert np.allclose(net.run(x), again.run(x))
    assert again.hidden_ids == net.hidden_ids


def test_numbered_functions_cover_the_named_ones():
    assert [c[1][0] for c in tasks.boolean_function(2, 8).cases] == \
           [c[1][0] for c in tasks.AND.cases]
    assert len(tasks.boolean_function(3, 0).cases) == 8


def test_verdicts_are_computed_not_argued():
    pred = {"measure": "steps", "arm": "grow", "is": "<", "than_arm": "plain", "times": 0.8}
    good = {"arms": {"grow": {"steps": [10, 12, 11]}, "plain": {"steps": [40, None, 50]}}}
    assert protocol.judge(pred, good)["verdict"] == "supported"
    bad = {"arms": {"grow": {"steps": [45, 48, 50]}, "plain": {"steps": [40, 50, 50]}}}
    assert protocol.judge(pred, bad)["verdict"] == "refuted"
    few = {"arms": {"grow": {"steps": [10]}, "plain": {"steps": [40]}}}
    assert protocol.judge(pred, few)["verdict"] == "inconclusive"
    never = {"arms": {"grow": {"steps": [None] * 3}, "plain": {"steps": [None] * 3}}}
    assert protocol.judge(pred, never)["verdict"] == "inconclusive"


def test_an_experiment_must_be_registered_before_it_reports(tmp_path):
    path = tmp_path / "experiments.jsonl"
    with pytest.raises(ValueError):
        protocol.report("x1", {"arms": {}}, path=path)
    rec = dict(id="x1", agent="test", question="q", hypothesis="h",
               prediction={"measure": "steps", "arm": "a", "is": "<", "value": 5},
               arms={"a": "the only arm"}, tasks=["and@0.1"], representation="signed@0.1",
               seeds=[0, 1, 2], budget={"steps": 10}, command="none", components={})
    protocol.register(rec, path=path)
    with pytest.raises(ValueError):
        protocol.register(rec, path=path)
    out = protocol.report("x1", {"arms": {"a": {"steps": [1, 2, 3]}}}, path=path)
    assert out["verdict"] == "supported"
    with pytest.raises(ValueError):
        protocol.report("x1", {"arms": {"a": {"steps": [1, 2, 3]}}}, path=path)


def test_times_is_refused_on_a_negative_measure():
    pred = {"measure": "m", "arm": "a", "is": ">", "than_arm": "b", "times": 0.9}
    res = {"arms": {"a": {"m": [-0.544] * 3}, "b": {"m": [-0.547] * 3}}}
    assert protocol.judge(pred, res)["verdict"] == "inconclusive"


def test_activation_is_the_plain_name_for_squash():
    a = Network(2, 1, hidden_activation="relu", output_activation="sigmoid")
    b = Network(2, 1, hidden_squash="relu", output_squash="sigmoid")
    assert (a.hidden_activation, a.output_activation) == ("relu", "sigmoid")
    assert (a.hidden_squash, a.output_squash) == (b.hidden_squash, b.output_squash)

# ---- network 0.3 (round five): per-node activation, delays, gates, cross-entropy, work counts, matrix path ----
from growing_networks.core.network import VERSION
def random_net(seed, n_in=3, n_out=2, n_hid=6, acts=("tanh", "relu", "sigmoid", "identity"), gates=False, delays=False):
    r = np.random.default_rng(seed)
    net = Network(n_in, n_out, "tanh", "identity")
    hs = [net.add_node(bias=float(r.normal(0, .3)), activation=acts[k % len(acts)]) for k in range(n_hid)]
    for h in hs:
        for i in net.input_ids:
            net.add_connection(i, h, float(r.normal(0, 1)))
    for k, h in enumerate(hs):                               # hidden nodes reading hidden nodes
        for h2 in hs[k + 1:]:
            if r.random() < .5:
                net.add_connection(h, h2, float(r.normal(0, 1)))
    for h in hs:
        for o in net.output_ids:
            net.add_connection(h, o, float(r.normal(0, 1)))
    if gates:
        for k, h in enumerate(hs):
            if k % 2 == 0:
                net.add_connection(net.input_ids[k % n_in], h, float(r.normal(0, 1)), kind="gate")
                net.set_activation(h, ["tanh", "sigmoid"][(k // 2) % 2], gate=True)
    if delays:
        net.add_connection(hs[0], hs[0], 0.4, delay=1)
        net.add_connection(net.output_ids[0], hs[2], 0.3, delay=2)
        net.add_connection(hs[3], hs[1], -0.5, delay=1)
    return net


def _loss(net, xs, ys, mask, loss):
    return net.loss_and_gradients(xs, ys, mask, loss)[0]


def check_gradient(net, xs, ys, mask, loss, eps=1e-6):
    L, gw, gb, gg = net.loss_and_gradients(xs, ys, mask, loss)
    for i, j in zip(*np.nonzero(net.exists)):
        up, dn = net.copy(), net.copy()
        up.weight[i, j] += eps
        dn.weight[i, j] -= eps
        fd = (_loss(up, xs, ys, mask, loss) - _loss(dn, xs, ys, mask, loss)) / (2 * eps)
        assert fd == pytest.approx(gw[i, j], abs=1e-6)
    for j in range(net.n_inputs, net.n_nodes):
        up, dn = net.copy(), net.copy()
        up.bias[j] += eps
        dn.bias[j] -= eps
        fd = (_loss(up, xs, ys, mask, loss) - _loss(dn, xs, ys, mask, loss)) / (2 * eps)
        assert fd == pytest.approx(gb[j], abs=1e-6)
    for i, j in zip(*np.nonzero(net.gate_exists)):
        up, dn = net.copy(), net.copy()
        up.gate_weight[i, j] += eps
        dn.gate_weight[i, j] -= eps
        fd = (_loss(up, xs, ys, mask, loss) - _loss(dn, xs, ys, mask, loss)) / (2 * eps)
        assert fd == pytest.approx(gg[i, j], abs=1e-6)


def test_version_is_0_3():
    assert VERSION == "0.3"


def test_the_matrix_path_gives_the_node_by_node_numbers():
    for seed in range(4):
        net = random_net(seed, gates=seed % 2 == 1)
        x = np.random.default_rng(seed + 10).normal(size=(17, 3))
        assert np.allclose(net.run(x), net.run(x, fast=False), atol=1e-12, rtol=0)
        s = [net.hidden_ids[1]]
        assert np.allclose(net.run(x, silence=s), net.run(x, silence=s, fast=False), atol=1e-12, rtol=0)


def test_the_matrix_path_gives_the_old_networks_numbers():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).parents[1] / "work" / "core_next" / "network_v02.py"
    if not path.exists():
        pytest.skip("the 0.2 reference copy is only in the core_next folder")
    spec = importlib.util.spec_from_file_location("old_net", path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    new = Network(3, 2, "tanh", "sigmoid")
    o = old.Network(3, 2, "tanh", "sigmoid")
    for net in (new, o):
        r = np.random.default_rng(3)
        hs = [net.add_node(bias=float(r.normal())) for _ in range(5)]
        for h in hs:
            for i in net.input_ids:
                net.add_connection(i, h, float(r.normal()))
            for q in net.output_ids:
                net.add_connection(h, q, float(r.normal()))
        net.add_connection(hs[0], hs[3], 0.7)
    x = np.random.default_rng(4).normal(size=(9, 3))
    y = np.random.default_rng(5).normal(size=(9, 2))
    assert np.allclose(new.run(x), o.run(x), atol=1e-14, rtol=0)
    e1, gw1, gb1 = new.error_and_slopes(x, y)
    e2, gw2, gb2 = o.error_and_slopes(x, y)
    assert e1 == pytest.approx(e2, abs=1e-14) and np.allclose(gw1, gw2, atol=1e-13) and np.allclose(gb1, gb2, atol=1e-13)
    again = Network.from_dict(json.loads(json.dumps(o.to_dict())))      # a saved 0.2 network loads and runs the same
    assert np.allclose(again.run(x), o.run(x), atol=1e-14)


@pytest.mark.parametrize("loss", ["squared", "cross_entropy"])
def test_gradients_are_exact_with_per_node_activations_gates_and_hidden_reads_hidden(loss):
    net = random_net(1, gates=True)
    r = np.random.default_rng(7)
    xs = r.normal(size=(1, 8, 3))
    ys = np.where(r.random((1, 8, 2)) > .5, 1.0, -1.0)
    check_gradient(net, xs, ys, np.ones((1, 8), bool), loss)


@pytest.mark.parametrize("loss", ["squared", "cross_entropy"])
def test_gradients_through_time_are_exact_with_delays(loss):
    net = random_net(2, gates=True, delays=True)
    r = np.random.default_rng(8)
    xs = r.normal(size=(5, 6, 3))
    ys = np.where(r.random((5, 6, 2)) > .5, 1.0, -1.0)
    mask = r.random((5, 6)) > .3
    check_gradient(net, xs, ys, mask, loss)


def test_error_and_slopes_still_returns_three_things_and_offers_slopes_for_new_pairs():
    net = random_net(3)
    x = np.random.default_rng(1).normal(size=(6, 3))
    y = np.random.default_rng(2).normal(size=(6, 2))
    out = net.error_and_slopes(x, y)
    assert len(out) == 3
    i, j = net.index(net.input_ids[0]), net.index(net.output_ids[0])
    assert not net.exists[i, j] and out[1][i, j] != 0.0
    e_ce = net.error_and_slopes(x, y, loss="cross_entropy")[0]
    assert e_ce > 0 and e_ce != out[0]


def test_each_node_has_its_own_activation_function():
    net = Network(1, 1, "tanh", "identity")
    h = net.add_node()
    net.add_connection(0, h, 1.0)
    net.add_connection(h, net.output_ids[0], 1.0)
    x = np.array([[-2.0]])
    assert net.run(x)[0, 0] == pytest.approx(np.tanh(-2.0))
    net.set_activation(h, "relu")
    assert net.run(x)[0, 0] == 0.0
    net.set_activation(h, "identity")
    assert net.run(x)[0, 0] == -2.0
    assert net.log[-1]["op"] == "set_activation" and net.op_counts["set_activation"] == 2
    with pytest.raises(ValueError):
        net.set_activation(h, "swish")
    with pytest.raises(ValueError):
        net.set_activation(0, "relu")
    h2 = net.add_node()
    assert net.activation_of(h2) == "tanh" and net.activation_of(h) == "identity"
    assert net.copy().activation_of(h) == "identity"


def test_a_delay_remembers_and_loops_are_only_allowed_through_a_delay():
    net = Network(1, 1, "tanh", "identity")
    h = net.add_node()
    o = net.output_ids[0]
    net.add_connection(0, h, 1.0)
    net.add_connection(h, o, 1.0)
    with pytest.raises(ValueError):
        net.add_connection(h, h, 1.0)                   # a loop with no delay
    with pytest.raises(ValueError):
        net.add_connection(o, h, 1.0)                   # backwards with no delay
    net.add_connection(h, h, 0.5, delay=1)              # a loop through a delay is fine
    net.add_connection(o, h, 0.25, delay=2)             # an output back to a hidden node
    with pytest.raises(ValueError):
        net.add_connection(h, 0, 1.0, delay=1)          # never into an input
    net2 = Network(1, 1, "identity", "identity")
    a = net2.add_node()
    net2.add_connection(0, a, 1.0)
    net2.add_connection(a, net2.output_ids[0], 1.0)
    net2.add_connection(a, a, 1.0, delay=1)             # a(t) = x(t) + a(t-1): a running sum
    xs = np.array([1.0, 2.0, 3.0, 4.0]).reshape(4, 1, 1)
    assert list(net2.run_stream(xs)[:, 0, 0]) == [1.0, 3.0, 6.0, 10.0]
    assert net2.run(np.array([[5.0]]))[0, 0] == 5.0     # in a single question the delayed value is zero


def test_a_gate_multiplies_the_targets_output_and_may_flip_its_sign():
    net = Network(2, 1, "identity", "identity")
    h = net.add_node(bias=0.5)
    net.add_connection(0, h, 2.0)                       # z = 2 x0 + 0.5
    net.add_connection(h, net.output_ids[0], 1.0)
    net.add_connection(1, h, 1.5, kind="gate")          # m = tanh(1.5 x1)
    assert net.n_gates == 1 and net.has_connection(1, h, kind="gate") and not net.has_connection(1, h)
    x = np.array([[1.0, 1.0], [1.0, -1.0], [1.0, 0.0]])
    expect = np.tanh(1.5 * x[:, 1]) * (2.0 * x[:, 0] + 0.5)
    assert np.allclose(net.run(x)[:, 0], expect)
    assert expect[0] > 0 > expect[1] and expect[2] == 0.0
    net.set_activation(h, "sigmoid", gate=True)         # the gate from 0 to 1 cannot flip a sign
    assert (net.run(x)[:, 0] > 0).all()
    net.set_activation(h, "hard_signed", gate=True)
    assert list(np.sign(net.run(x)[:, 0])) == [1.0, -1.0, 0.0]
    assert net.run(x)[2, 0] == 0.0                      # exactly off
    with pytest.raises(ValueError):
        net.add_connection(1, h, 1.0, kind="gate")      # already exists
    with pytest.raises(ValueError):
        net.add_connection(h, 1, 1.0, kind="gate")      # gates also run forward only
    with pytest.raises(ValueError):
        net.set_activation(h, "swish", gate=True)


def test_gate_operations_follow_the_ordinary_ones():
    net = random_net(5, gates=True)
    (s, d, w, p) = net.gates()[0]
    net.change_weight(s, d, 0.25, kind="gate")
    assert net.gates()[0][2] == pytest.approx(w + 0.25)
    net.change_plasticity(-1.0, src=s, dst=d, kind="gate")
    net.change_weight(s, d, 5.0, kind="gate")
    assert net.gates()[0][2] == pytest.approx(w + 0.25)             # frozen
    n = net.n_gates
    net.remove_connection(s, d, kind="gate")
    assert net.n_gates == n - 1
    with pytest.raises(ValueError):
        net.remove_connection(s, d, kind="gate")
    net.remove_node(net.hidden_ids[0])                              # takes its gate with it
    assert net.gate_exists.shape == (net.n_nodes, net.n_nodes)


def test_gradient_descent_trains_gates_and_never_changes_the_shape():
    net = random_net(6, gates=True)
    r = np.random.default_rng(1)
    x = r.normal(size=(12, 3))
    y = np.where(r.random((12, 2)) > .5, 1.0, -1.0)
    size, g0 = net.size(), net.gates()
    first = net.gradient_step(x, y, 0.1, loss="cross_entropy")
    for _ in range(100):
        last = net.gradient_step(x, y, 0.1, loss="cross_entropy")
    assert last < first and net.size() == size and net.n_gates == len(g0)
    assert any(abs(a[2] - b[2]) > 1e-9 for a, b in zip(g0, net.gates()))


def test_saving_and_loading_keep_activations_delays_and_gates():
    net = random_net(7, gates=True, delays=True)
    again = Network.from_dict(json.loads(json.dumps(net.to_dict())))
    xs = np.random.default_rng(2).normal(size=(4, 5, 3))
    assert np.allclose(net.run_stream(xs), again.run_stream(xs))
    assert again.gate_name == net.gate_name and (again.delay == net.delay).all()
    assert net.to_dict()["network_version"] == "0.3"


def test_work_counts_compute_and_memory():
    net = Network(2, 1, "tanh", "identity")
    h = net.add_node()
    net.add_connection(0, h, 1.0)
    net.add_connection(1, h, 1.0)
    net.add_connection(h, net.output_ids[0], 1.0)
    net.track_work = True
    net.run(np.array([[1.0, 1.0], [1.0, 0.0]]))            # a zero input costs nothing
    assert net.work["forward_mult"] == 3 + 2               # h: x0,x1 on one question, x0 on the other; output: h on both
    assert net.work["forward_add"] == net.work["forward_mult"] + 2 * 2
    assert net.memory()["total"] == 3 + 2                  # three weights, two biases (hidden and output)
    assert net.memory(rule_state=7)["total"] == 12


def test_a_switched_off_gate_costs_nothing():
    net = Network(2, 1, "tanh", "identity")
    hs = [net.add_node() for _ in range(4)]
    for h in hs:
        net.add_connection(net.input_ids[0], h, 1.0)
        net.add_connection(h, net.output_ids[0], 1.0)
        net.add_connection(net.input_ids[1], h, 1.0, kind="gate")
        net.set_activation(h, "hard_signed", gate=True)
    net.track_work = True
    net.run(np.array([[1.0, 1.0]]))
    on = net.work["forward_mult"]
    net.work.clear()
    net.run(np.array([[1.0, 0.0]]))                         # every gate is off: no node is computed
    off = net.work["forward_mult"]
    assert off < on and net.run(np.array([[1.0, 0.0]]))[0, 0] == 0.0


def test_the_update_is_counted():
    net = random_net(8)
    net.track_work = True
    x = np.random.default_rng(1).normal(size=(5, 3))
    y = np.random.default_rng(2).normal(size=(5, 2))
    net.gradient_step(x, y, 0.1)
    n_params = net.n_connections + sum(k != "in" for k in net.kind)
    assert net.work["update_mult"] == n_params and net.work["update_add"] == n_params
    assert net.work["backward_mult"] > 0 and net.work["forward_mult"] > 0
    m, a = net.compute()
    assert m > 0 and a > 0


def test_the_networks_own_count_equals_the_interpreters_count_on_an_ungated_network():
    from growing_networks.work.language import work2
    for seed in range(3):
        r = np.random.default_rng(seed)
        net = Network(3, 2, "tanh", "tanh")
        hs = [net.add_node(bias=float(r.normal(0, .3))) for _ in range(5)]
        for h in hs:
            for i in net.input_ids:
                net.add_connection(i, h, float(r.normal()))
        for k, h in enumerate(hs):
            for h2 in hs[k + 1:]:
                if r.random() < .4:
                    net.add_connection(h, h2, float(r.normal()))
        for h in hs:
            for o in net.output_ids:
                net.add_connection(h, o, float(r.normal()))
        x = r.normal(size=(7, 3))
        x[:2, 0] = 0.0
        y = r.normal(size=(7, 2))
        net.track_work = True
        net.error_and_slopes(x, y)
        fm, fa = work2.forward_cost(net, net._act)
        bm, ba = work2.backward_cost(net, net._act, y)
        assert (net.work["forward_mult"], net.work["forward_add"], net.work["backward_mult"], net.work["backward_add"]) == (fm, fa, bm, ba)
