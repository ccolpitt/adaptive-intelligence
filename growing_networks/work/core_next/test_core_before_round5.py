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
