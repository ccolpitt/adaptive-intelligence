"""The extension network (extnet.py): per-node activation functions (operation 11) and delayed connections. Run:
    PYTHONPATH=. taskset -c 12 .venv/bin/python -m pytest growing_networks/work/language/test_ext.py -q
"""
import numpy as np
import pytest
from growing_networks.work.language import extnet as X


def test_a_delayed_connection_delivers_the_value_from_d_steps_ago():
    net = X.ExtNetwork(1, 1, output_squash="identity")
    x, o = net.input_ids[0], net.output_ids[0]
    net.add_connection(x, o, 1.0, delay=2)
    out = net.run_stream(np.array([1.0, 2.0, 3.0, 4.0]).reshape(4, 1, 1))[:, 0, 0]
    assert list(out) == [0.0, 0.0, 1.0, 2.0]


def test_a_delay_0_connection_must_go_forward_and_a_delayed_one_may_loop():
    net = X.ExtNetwork(1, 1)
    h = net.add_node()
    with pytest.raises(ValueError):
        net.add_connection(h, net.input_ids[0], 0.1)             # into an input: never
    with pytest.raises(ValueError):
        net.add_connection(net.output_ids[0], h, 0.1)            # backwards with delay 0
    net.add_connection(net.output_ids[0], h, 0.1, delay=1)       # backwards through a delay: allowed
    net.add_connection(h, h, 0.2, delay=1)                       # a node reading its own past
    assert net.delay[net.index(h), net.index(h)] == 1


def test_operation_11_sets_one_nodes_activation_function():
    net = X.ExtNetwork(1, 1, output_squash="identity")
    h = net.add_node()
    net.add_connection(net.input_ids[0], h, 1.0)
    net.add_connection(h, net.output_ids[0], 1.0)
    x = np.array([[[-2.0]]])
    assert net.run_stream(x)[0, 0, 0] == pytest.approx(np.tanh(-2.0))
    net.set_activation(h, "relu")
    assert net.run_stream(x)[0, 0, 0] == 0.0
    net.set_activation(h, "identity")
    assert net.run_stream(x)[0, 0, 0] == -2.0
    assert net.log[-1]["op"] == "set_activation"
    with pytest.raises(ValueError):
        net.set_activation(h, "swish")
    with pytest.raises(ValueError):
        net.set_activation(net.input_ids[0], "relu")


def test_the_structure_arrays_follow_node_insertion_and_removal_and_copy():
    net = X.memory_network(np.random.default_rng(0), hidden=2)
    n0 = net.n_nodes
    h = net.add_node(activation="sigmoid")
    assert net.delay.shape == (n0 + 1, n0 + 1) and net.act_name[net.index(h)] == "sigmoid"
    c = net.copy()
    net.remove_node(h)
    assert net.delay.shape == (n0, n0) and c.delay.shape == (n0 + 1, n0 + 1)
    assert int(net.delay.sum()) == 1                              # the one delayed connection


@pytest.mark.parametrize("loss", X.LOSSES)
def test_gradient_through_time_equals_finite_differences(loss):
    xs, ys, mask = X.same_as_last()
    net = X.memory_network(np.random.default_rng(1), hidden=2)
    net.set_activation(net.hidden_ids[2], "relu")
    net.add_connection(net.hidden_ids[3], net.hidden_ids[3], 0.3, delay=1)   # a self-loop through a delay
    _, gw, gb = net.loss_and_gradient(xs, ys, mask, loss)
    worst = 0.0
    for i, j in zip(*np.nonzero(net.exists)):
        net.weight[i, j] += 1e-6
        up = net.loss_and_gradient(xs, ys, mask, loss)[0]
        net.weight[i, j] -= 2e-6
        down = net.loss_and_gradient(xs, ys, mask, loss)[0]
        net.weight[i, j] += 1e-6
        worst = max(worst, abs((up - down) / 2e-6 - gw[i, j]))
    assert worst < 1e-6


def test_the_task_is_complete_and_a_memoryless_network_gets_exactly_half_at_best():
    xs, ys, mask = X.same_as_last()
    assert xs.shape == (4, 16, 1) and int(mask.sum()) == 48
    best = 0.0
    for f in ((1, 1), (-1, -1), (1, -1), (-1, 1)):             # every function of the present input alone (two values of x)
        pred = np.where(xs == 1, f[0], f[1])
        best = max(best, float((np.sign(pred) == ys)[mask[:, :, None]].mean()))
    assert best == 0.5
    net = X.memory_network(np.random.default_rng(0), delayed=False)
    X.adam_train(net, xs, ys, mask, 200)
    assert net.step_accuracy(xs, ys, mask) <= 0.5 + 1e-9


def test_one_delayed_connection_learns_the_task():
    xs, ys, mask = X.same_as_last()
    net = X.memory_network(np.random.default_rng(300), hidden=6, scale=1.0)
    X.adam_train(net, xs, ys, mask, 1500)
    assert net.accuracy(xs, ys, mask) == 1.0
