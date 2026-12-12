"""Operation 11 inside the interpreter (the extended network). Run:
    PYTHONPATH=. taskset -c 12 .venv/bin/python -m pytest growing_networks/work/language/test_ext_interpreter.py -q
"""
import copy
from pathlib import Path
import numpy as np
from growing_networks.core import representations as R, tasks
from growing_networks.work.language import gnlang, extnet

HERE = Path(__file__).parent
load = lambda n: gnlang.load(HERE / "strategies" / f"{n}.json")


def test_an_extended_network_with_no_changes_behaves_exactly_as_the_core():
    base = load("grow-when-stuck")
    ext = copy.deepcopy(base)
    ext["network"] = {**ext.get("network", {}), "extended": True}
    for seed in (0, 1, 2):
        a = gnlang.run(base, [tasks.SAME], R.SIGNED, seed, {"steps": 400})
        b = gnlang.run(ext, [tasks.SAME], R.SIGNED, seed, {"steps": 400})
        for k in ("steps", "hidden", "connections", "work", "compute", "final_scores"):
            assert a[k] == b[k], k
        wa = sorted((c["from"], c["to"], c["weight"]) for c in a["network"]["connections"])
        wb = sorted((c["from"], c["to"], c["weight"]) for c in b["network"]["connections"])
        assert [x[:2] for x in wa] == [x[:2] for x in wb]
        assert np.allclose([x[2] for x in wa], [x[2] for x in wb], atol=1e-10, rtol=0)     # the sums are added in another order


def test_the_strategy_with_operation_11_masters_the_task_replays_and_uses_relu_on_the_new_nodes():
    s = load("activation-grow-and-choose-relu")
    for seed in (0, 1, 2):
        r = gnlang.run(s, [tasks.SAME], R.SIGNED, seed, {"steps": 3000})
        assert r["mastered"] == 1
        sets = [t for t in r["trace"] if t["op"] == "set_activation"]
        assert len(sets) == r["hidden"] >= 1 and all(t["name"] == "relu" for t in sets)
        net = gnlang.replay(r)
        assert isinstance(net, extnet.ExtNetwork)
        assert net.to_dict() == r["network"]
        assert [net.act_name[net.index(h)] for h in net.hidden_ids] == ["relu"] * r["hidden"]
        assert extnet.ExtNetwork.from_dict(r["network"]).to_dict() == r["network"]
