"""Builds the consistency page (docs/formal-language.md, section 17): for every operation, observation and construct of a rule, which
strategy files in strategies/ contain it, and which test checks it. A construct counts as exercised when its name appears as a key or as
a text value anywhere in a strategy file (the files are the ones the tests run and replay: test_language.py::test_replay_gives_identical_network).
    .venv/bin/python growing_networks/work/language/consistency_scan.py > growing_networks/work/language/consistency.md
"""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.work.language import gnlang

HERE = Path(__file__).parent
FILES = {p.stem: json.loads(p.read_text()) for p in sorted((HERE / "strategies").glob("*.json"))}


def tokens(x, out):
    if isinstance(x, dict):
        for k, v in x.items():
            out.add(k)
            tokens(v, out)
    elif isinstance(x, list):
        for v in x:
            tokens(v, out)
    elif isinstance(x, str):
        out.add(x)
    return out


TOK = {n: tokens(gnlang.normalise(s), set()) for n, s in FILES.items()}
SHORT = {n: n.replace("-", " ") for n in FILES}


def where(name, extra=()):
    hits = [n for n in FILES if name in TOK[n] or any(e in TOK[n] for e in extra)]
    return hits


def cell(hits):
    if not hits:
        return "**none**"
    return "`" + "`, `".join(hits[:2]) + "`" + (f" and {len(hits) - 2} more" if len(hits) > 2 else "")


GENERIC = "`test_language.py` runs and replays every file"
TESTS = {
    "set_activation": "`test_ext_interpreter.py`, `test_ext.py`, `test_core06.py`", "gates": "`test_core06.py`", "lowest_old": "`test_core06.py`", "mix": "`test_core06.py`", "gate": "`test_core06.py`",
    "delay": "`test_core06.py`, `c003`", "loss_function": "`test_core06.py`", "output_activation": "`test_core06.py`", "attribution": "`test_regions.py`", "ablation": "`test_regions.py` (alias of `dependence`)",
    "depth": "`test_regions.py`", "input_cone": "`test_regions.py`", "output_cone": "`test_regions.py`", "ball": "`test_regions.py`",
    "channel": "`test_regions.py`", "intersection": "`test_regions.py`", "difference": "`test_regions.py`",
    "memory": "`test_local.py`, `test_names.py`", "remember": "`test_local.py`", "apply": "`test_local.py`", "sign": "`test_work2.py`, `l020`",
    "sqrt": "`l020`", "pow": "`l020`", "div": "`l020`", "dependence": "`test_language.py`", "breaks": "`test_language.py`",
    "coactivity": "`test_local.py`", "at": "`test_local.py`", "mean_sq": "`test_local.py`", "stalled": "`test_language.py`",
}

OPS = [("1", "add a node", ["add_node"]), ("2", "remove a node", ["remove_node"]), ("3", "add a connection", ["add_connection"]),
       ("4", "remove a connection", ["remove_connection"]), ("5, 6", "change a weight", ["change_weight"]),
       ("7, 8", "change a bias", ["change_bias"]), ("9, 10", "change a plasticity", ["change_plasticity", "change_bias_plasticity"]),
       ("11", "set an activation function", ["set_activation"])]
print("### 17.1 Operations\n\n| # | Operation | Written as | Strategy files that use it | Test |\n|---|---|---|---|---|")
for num, name, acts in OPS:
    hits = sorted({h for a in acts for h in where(a)})
    print(f"| {num} | {name} | {', '.join('`' + a + '`' for a in acts)} | {cell(hits)} | {TESTS.get(acts[0], GENERIC)} |")
print("| 12 | change a node vector | not implemented | **none** | **none** (belongs to the agent `vectors`) |")
print("| 3 (gate) | add a gate connection (0.6) | `add_connection` on the set `{\"gates\": ...}` | " + cell(where("gates")) + " | `test_core06.py` |")
print("| 3 (delay) | add a connection with a delay (0.6) | `add_node` with `delay` | " + cell(where("delay")) + " | `test_core06.py`, `c003` |")

groups = [
    ("17.2 Observations (what a rule may read)", sorted(gnlang.QUANTITIES) + ["error", "score", "size", "tasks_left", "tasks_seen", "steps_since_change", "slope_norm",
                                                                             "slope_norm_allowed", "ago", "steps_on_task", "gain", "n_tasks", "count", "max", "min"]),
    ("17.3 Conditions", sorted(gnlang.CONDS - set(gnlang.CMP)) + sorted(gnlang.CMP)),
    ("17.4 Number expressions", sorted(gnlang.EXPRS - {"error", "score", "size", "tasks_left", "tasks_seen", "steps_since_change", "slope_norm", "slope_norm_allowed",
                                                       "ago", "steps_on_task", "gain", "n_tasks", "count", "max", "min", "slope", "pull"})),
    ("17.5 Actions", sorted(gnlang.ACTIONS)),
    ("17.6 Node sets, task references and region forms", sorted(gnlang.NODE_SETS) + sorted(gnlang.TASK_REFS) + sorted(gnlang.REGION_FORMS) + ["outputs_of", "union", "pairs", "gates", "lowest_old", "mix", "of", "top", "bottom", "sorted", "random", "where"]),
    ("17.7 Strategy parts", ["language", "name", "network", "params", "setup", "rules", "kernels", "memory", "watch", "extended", "layout", "hidden_squash", "loss_function", "output_activation", "delay", "gates", "gate"]),
]
missing = []
for title, names in groups:
    print(f"\n### {title}\n\n| Name | Strategy files that use it | Test |\n|---|---|---|")
    for n in names:
        hits = where(n)
        if n == "ablation":
            hits = where("dependence")
        test = TESTS.get(n, GENERIC if hits else "**none**")
        print(f"| `{n}` | {cell(hits)} | {test} |")
        if not hits and n not in TESTS and n not in missing:
            missing.append(n)
print("\n**Not exercised by any strategy file in `strategies/`:** " + (", ".join(f"`{m}`" for m in missing) or "none") + ".")
print("\n`test_language.py` runs and replays every file in `strategies/`; `test_local.py`, `test_work2.py`, `test_regions.py`, `test_ext.py`, `test_ext_interpreter.py` and `test_names.py` test the 0.4 and 0.5 additions as named. "
      "The generated strategies of section 8 (`gnlang`'s generator, tested by `test_generated_strategies_are_valid_run_and_replay`) exercise more of the conditions and set forms than the files do.")
