"""The standard names (language 0.5) are aliases of the 0.4 spellings: a strategy written with either runs identically. Run:
    PYTHONPATH=. taskset -c 12 .venv/bin/python -m pytest growing_networks/work/language/test_names.py -q
"""
import json
from pathlib import Path
from growing_networks.core import representations as R, tasks
from growing_networks.work.language import gnlang

HERE = Path(__file__).parent
REVERSE = {"memory": "rule_state", "remember": "set_rule_state", "hidden_squash": "hidden_activation", "error": "loss",
           "score": "accuracy", "mastered": "learned", "slope": "gradient", "dependence": "ablation_effect"}
VALUE = {"slope": "gradient", "abs_slope": "abs_gradient"}


def new_names(x, own=False):
    """The same strategy written with the 0.5 names (keys, and the quantity names that appear as strings)."""
    if isinstance(x, list):
        return [new_names(v) for v in x]
    if isinstance(x, str):
        return VALUE.get(x, x)
    if not isinstance(x, dict):
        return x
    out = {}
    for k, v in x.items():
        key = REVERSE.get(k, k)
        if isinstance(v, str) and k in ("param", "memory", "name", "kernel", "item", "on", "over", "by"):
            out[key] = v if k in ("param", "memory", "name", "kernel") else new_names(v)
        elif k in ("memory", "params", "kernels") and isinstance(v, dict):
            out[key] = {n: new_names(b) for n, b in v.items()}
        else:
            out[key] = new_names(v)
    return out


def test_every_example_strategy_runs_the_same_with_the_new_names():
    done = 0
    for name in ("local-momentum", "opt-adam", "opt-adamw", "grow-when-stuck", "sequence-reuse-protect-prune", "local-per-connection-step-from-running-averages"):
        old = gnlang.load(HERE / "strategies" / f"{name}.json")
        new = new_names(old)
        assert json.dumps(new, sort_keys=True) != json.dumps(old, sort_keys=True) or name == "grow-when-stuck"
        ts = [tasks.SAME, tasks.AND] if "sequence" in name else [tasks.SAME]
        a = gnlang.run(old, ts, R.SIGNED, 1, {"steps": 150})
        b = gnlang.run(new, ts, R.SIGNED, 1, {"steps": 150})
        assert a["network"] == b["network"] and a["work"] == b["work"] and a["compute"] == b["compute"], name
        done += 1
    assert done == 6


def test_names_chosen_by_the_author_are_not_renamed():
    s = gnlang.load(HERE / "strategies" / "opt-adam.json")
    s = json.loads(json.dumps(s).replace('"m"', '"loss"').replace('"mb"', '"gradient"'))     # rule state called 'loss' and 'gradient'
    a = gnlang.run(gnlang.load(HERE / "strategies" / "opt-adam.json"), [tasks.SAME], R.SIGNED, 0, {"steps": 50})
    b = gnlang.run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 50})
    assert a["network"] == b["network"]
