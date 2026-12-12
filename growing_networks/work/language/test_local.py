"""Tests for memory in strategies and for local rules (language 0.4).
    taskset -c 13 .venv/bin/python -m pytest growing_networks/work/language/test_local.py -q
"""
import copy, json, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "growing_networks" / "work" / "tasks"))
from growing_networks.core import representations as R, tasks
from growing_networks.work.language import gnlang

HERE = Path(__file__).parent
load = lambda n: gnlang.load(HERE / "strategies" / f"{n}.json")


def flat(nd):
    c = sorted(nd["connections"], key=lambda c: (c["from"], c["to"]))
    return np.array([x["weight"] for x in c] + [n["bias"] for n in nd["nodes"]])


def test_gradient_descent_written_as_a_local_rule_equals_the_plain_strategy():
    for task in (tasks.SAME, tasks.AND):
        for seed in (0, 1):
            a = gnlang.run(load("local-gradient-descent-as-a-local-rule"), [task], R.SIGNED, seed, {"steps": 400})
            b = gnlang.run(load("local-gradient-descent-as-a-local-rule"), [task], R.SIGNED, seed, {"steps": 400, "vector": False})
            assert a["network"] == b["network"]
            assert gnlang.replay(a).to_dict() == a["network"]


def _plain_gd_equivalent(seed, task):
    s = load("local-gradient-descent-as-a-local-rule")
    plain = copy.deepcopy(s)
    del plain["kernels"]
    plain["rules"] = [{"when": "always", "do": [
        {"change_weight": {"on": "existing", "by": {"times": [-0.5, "slope"]}}},
        {"change_bias": {"on": "computing", "by": {"times": [-0.5, "slope"]}}}]}, s["rules"][1]]
    return gnlang.run(s, [task], R.SIGNED, seed, {"steps": 400}), gnlang.run(plain, [task], R.SIGNED, seed, {"steps": 400})


def test_kernel_form_equals_the_written_out_form_bit_for_bit():
    for seed in (0, 1, 2):
        a, b = _plain_gd_equivalent(seed, tasks.SAME)
        assert a["network"] == b["network"] and a["steps"] == b["steps"] and a["work"] == b["work"]


@pytest.mark.parametrize("name", ["local-per-connection-step-from-running-averages", "local-momentum", "local-oja-no-error-signal"])
def test_vector_path_equals_one_item_at_a_time(name):
    s = load(name)
    for seed in (0, 1):
        a = gnlang.run(s, [tasks.SAME], R.SIGNED, seed, {"steps": 150})
        b = gnlang.run(s, [tasks.SAME], R.SIGNED, seed, {"steps": 150, "vector": False})
        wa, wb = flat(a["network"]), flat(b["network"])
        assert np.allclose(wa, wb, atol=1e-12, rtol=0), np.abs(wa - wb).max()
        assert gnlang.replay(a).to_dict() == a["network"]          # the bulk trace entries replay


def test_adam_as_data_equals_the_hand_written_adam_step_by_step():
    """The per-connection step rule written as data follows fastnet's Adam on the bracket task, trajectory
    for trajectory (same start), for 200 steps."""
    import fastnet, ladder_v1 as L
    from t005_ladder_difficulty import Rep
    task = L.BRACKETS
    rep = Rep(task, "one_hot")
    x, y = rep.inputs(task), rep.targets(task)
    fnet = fastnet.Net(rep.width, [6], task.n_outputs, np.random.default_rng(3), 0.5)
    s = load("local-per-connection-step-from-running-averages")
    s["setup"] = []
    s["params"]["rate"] = 0.01
    run = gnlang.Run(s, [task], rep, 0, {"steps": 200, "trace": False})
    run.net = fnet.to_core()
    run.born_node = {i: 0 for i in run.net.node_id}
    run.start_spec = {"n_inputs": run.net.n_inputs, "n_outputs": run.net.n_outputs, "hidden_squash": "tanh", "output_squash": "identity"}
    # core Network's output squash comes from the representation; the run's own net replaced by a copy with identity outputs
    res = run.go()
    fastnet.train(fnet, x, y, 0.01, 200, opt="adam", check_every=10 ** 9)
    ref = fnet.to_core()
    diff = np.abs(flat(res["network"]) - flat(ref.to_dict())).max()
    assert diff < 1e-9, diff


def test_locality_is_enforced():
    s = load("local-gradient-descent-as-a-local-rule")
    bad = copy.deepcopy(s)
    bad["kernels"]["gd_connection"]["do"][0]["change_weight"]["by"] = {"error": "current"}
    with pytest.raises(gnlang.StrategyError):
        gnlang.check(bad)
    bad2 = copy.deepcopy(s)
    bad2["kernels"]["gd_connection"]["do"][0]["change_weight"]["on"] = "existing"
    with pytest.raises(gnlang.StrategyError):
        gnlang.check(bad2)
    bad3 = copy.deepcopy(s)
    bad3["kernels"]["gd_connection"]["do"][0]["change_weight"]["by"] = {"size": "hidden"}
    with pytest.raises(gnlang.StrategyError):
        gnlang.check(bad3)


def test_kernel_size_does_not_depend_on_the_network():
    s = load("local-per-connection-step-from-running-averages")
    size = gnlang.kernel_size(s, "adam_connection")
    for n_hidden in (2, 40):
        t = copy.deepcopy(s)
        t["setup"] = [{"when": "always", "do": [{"add_node": {"connect_from": "inputs", "connect_to": "outputs", "strength": {"normal": 0.5}}}] * n_hidden}]
        gnlang.check(t)
        assert gnlang.kernel_size(t, "adam_connection") == size


def test_oja_uses_no_error_signal():
    s = load("local-oja-no-error-signal")
    assert not gnlang.Run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 5}).uses_error
    res = gnlang.run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 50})
    assert res["work"] > 0 and res["steps"] == 50


def test_memory_is_dropped_with_its_connection():
    s = load("local-momentum")
    r = gnlang.Run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 3})
    r.go()
    c = next(iter(r.mem["m"]))
    r.apply("remove_connection", src=c[0], dst=c[1])
    assert c not in r.mem["m"]
