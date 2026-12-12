"""Addresses and regions (regions.py, gnlang 0.5 set forms) and the three strategies that use them. Run:
    PYTHONPATH=. taskset -c 12 .venv/bin/python -m pytest growing_networks/work/language/test_regions.py -q
"""
import json
from pathlib import Path
import numpy as np
import pytest
from growing_networks.core import representations as R, tasks
from growing_networks.core.network import Network
from growing_networks.work.language import gnlang, regions

HERE = Path(__file__).parent
load = lambda n: gnlang.load(HERE / "strategies" / f"{n}.json")


def hand():
    """in0 in1 -> h2 -> h3 -> out ; in1 -> h3 ; in0 -> h4 (a dead end) ; h4 is not connected to the output."""
    net = Network(2, 1)
    h2, h3, h4 = net.add_node(), net.add_node(), net.add_node()
    i0, i1 = net.input_ids
    o = net.output_ids[0]
    for a, b in [(i0, h2), (i1, h2), (h2, h3), (i1, h3), (h3, o), (i0, h4)]:
        net.add_connection(a, b, 0.5)
    return net, (i0, i1, h2, h3, h4, o)


def test_depth_cones_and_balls_on_a_hand_built_network():
    net, (i0, i1, h2, h3, h4, o) = hand()
    ix = net.index
    d = regions.depth(net.exists)
    assert [int(d[ix(v)]) for v in (i0, i1, h2, h3, h4, o)] == [0, 0, 1, 2, 1, 3]
    assert regions.input_cone(net.exists, [ix(o)]) == {ix(v) for v in (i0, i1, h2, h3)}
    assert regions.output_cone(net.exists, [ix(h2)]) == {ix(h3), ix(o)}
    assert regions.output_cone(net.exists, [ix(h4)]) == set()
    assert regions.ball(net.exists, [ix(h3)], 1) == {ix(v) for v in (h3, h2, i1, o)}
    assert regions.ball(net.exists, [ix(h3)], 2) == {ix(v) for v in (h3, h2, i1, o, i0)}
    assert regions.distances(net.exists, ix(i0))[ix(o)] == 3


def test_a_delayed_connection_does_not_deepen_and_a_delay_0_loop_is_refused():
    E = np.zeros((3, 3), bool)
    D = np.zeros((3, 3), int)
    E[0, 1] = E[1, 2] = E[2, 1] = True
    D[2, 1] = 1                                         # a loop through a delay
    assert list(regions.depth(E, D)) == [0, 1, 2]
    D[2, 1] = 0
    with pytest.raises(ValueError):
        regions.depth(E, D)


def make_run(net):
    s = load("gradient-only")
    s["setup"] = []
    run = gnlang.Run(s, [tasks.AND], R.SIGNED, 0, {"steps": 0})
    run.net = net
    run.born_node = {i: 0 for i in net.node_id}
    return run


def test_the_interpreter_reads_every_region_form():
    net, (i0, i1, h2, h3, h4, o) = hand()
    run = make_run(net)
    it = lambda spec: run.items(spec, "node")
    assert it({"depth": 1}) == [h2, h4]
    assert it({"depth": [0, 1]}) == [i0, i1, h2, h4]
    assert it({"input_cone": {"list": [o]}}) == [i0, i1, h2, h3]
    assert it({"input_cone": "outputs", "inclusive": True}) == [i0, i1, h2, h3, o]
    assert it({"output_cone": {"list": [i0]}}) == [h2, h3, h4, o]
    assert it({"ball": {"of": {"list": [h3]}, "k": 1}}) == [i1, h2, h3, o]
    assert it({"channel": "in"}) == [i0, i1] and it({"channel": "out"}) == [o]
    assert it({"intersection": [{"output_cone": {"list": [i0]}}, "hidden"]}) == [h2, h3, h4]
    assert it({"difference": ["hidden", {"input_cone": "outputs"}]}) == [h4]
    assert it({"union": [{"depth": 0}, {"depth": 3}]}) == [i0, i1, o]
    gnlang.check({**load("gradient-only"), "rules": [{"when": "always", "do": [
        {"remove_node": {"on": {"difference": ["hidden", {"input_cone": "outputs"}]}}}]}]})


def test_attribution_is_the_mean_of_activation_times_loss_derivative_and_matches_a_finite_difference():
    net, ids = hand()
    rng = np.random.default_rng(0)
    net.weight[net.exists] = rng.normal(0, 0.8, int(net.exists.sum()))
    x = np.array([[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
    y = np.array([[1.0], [-1.0], [1.0]])
    A = regions.attribution(net, x, y)
    # d loss_q / d a_v for one question, by forcing node v's output to a + eps (through a one-off forward pass)
    def loss_with(v, q, a_val):
        a = np.zeros(net.n_nodes)
        a[:2] = x[q]
        w = net.weight * net.exists
        for j in range(2, net.n_nodes):
            a[j] = np.tanh(a[:j] @ w[:j, j] + net.bias[j]) if j != v else a_val
            if j == v:
                pass
            # re-run later nodes from the forced value
        return 0.5 * (a[-1] - y[q, 0]) ** 2
    def forward_forced(v, q, a_val):
        a = np.zeros(net.n_nodes)
        a[:2] = x[q]
        w = net.weight * net.exists
        for j in range(2, net.n_nodes):
            a[j] = a_val if j == v else np.tanh(a[:j] @ w[:j, j] + net.bias[j])
        return 0.5 * (a[-1] - y[q, 0]) ** 2
    net.run(x)
    act = net._act
    for v in range(net.n_nodes):
        tot = 0.0
        for q in range(3):
            eps = 1e-6
            g = (forward_forced(v, q, act[q, v] + eps) - forward_forced(v, q, act[q, v] - eps)) / (2 * eps) if v >= 2 else None
            if g is None:                              # an input node: force the input value instead
                xx = x.copy()
                def f(val):
                    a = np.zeros(net.n_nodes); a[:2] = x[q]; a[v] = val
                    w = net.weight * net.exists
                    for j in range(2, net.n_nodes):
                        a[j] = np.tanh(a[:j] @ w[:j, j] + net.bias[j])
                    return 0.5 * (a[-1] - y[q, 0]) ** 2
                g = (f(x[q, v] + eps) - f(x[q, v] - eps)) / (2 * eps)
            tot += abs(act[q, v] * g)
        assert abs(tot / 3 - A[v]) < 1e-6, (v, tot / 3, A[v])


def ids_in_cone_frozen_after_first_task(seed):
    s = load("region-freeze-the-input-cone-of-the-learned-output")
    pair = [tasks.SAME, tasks.AND]
    full = gnlang.run(s, pair, R.SIGNED, seed, {"steps": 3000})
    t_intro = [t["step"] for t in full["trace"] if t["op"] == "introduce_task"]
    return s, pair, full, t_intro


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_freezing_the_input_cone_keeps_the_first_answers_exactly(seed):
    s, pair, full, t_intro = ids_in_cone_frozen_after_first_task(seed)
    assert full["mastered"] == 1 and t_intro
    mid = gnlang.run(s, pair, R.SIGNED, seed, {"steps": t_intro[0]})
    x = R.SIGNED.inputs(tasks.SAME)
    a = Network.from_dict(mid["network"]).run(x)[:, 0]
    b = Network.from_dict(full["network"]).run(x)[:, 0]
    assert np.array_equal(a, b)                         # not close: identical, because nothing feeding that output can move


def test_the_node_added_reads_the_five_nodes_with_the_largest_attribution():
    s = load("region-add-a-node-reading-the-five-nodes-with-the-largest-attribution")
    t = tasks.AND_THEN_OR
    for seed in (0, 1, 2):
        start = Network.from_dict(gnlang.run(s, [t], R.SIGNED, seed, {"steps": 0})["network"])
        A = regions.attribution(start, R.SIGNED.inputs(t), R.SIGNED.targets(t))
        cand = start.input_ids + start.hidden_ids
        want = sorted(sorted(cand, key=lambda v: -A[start.index(v)])[:5])
        end = Network.from_dict(gnlang.run(s, [t], R.SIGNED, seed, {"steps": 1})["network"])
        new = [v for v in end.hidden_ids if v not in start.hidden_ids]
        assert len(new) == 1
        got = sorted(src for src, dst, _, _ in end.connections() if dst == new[0])
        assert got == want


def test_the_neighbourhood_rule_masters_the_task_and_replays():
    s = load("region-grow-a-node-that-reads-the-neighbourhood-of-the-output")
    r = gnlang.run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 3000})
    assert r["mastered"] == 1 and r["hidden"] >= 1
    assert gnlang.replay(r).to_dict() == r["network"]
