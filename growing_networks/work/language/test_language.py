"""Tests for the interpreter. Run:
    taskset -c 11 .venv/bin/python -m pytest growing_networks/work/language/test_language.py -q
"""
import copy, json, sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from growing_networks.core import evaluator, representations as R, tasks
from growing_networks.work.language import gnlang, grammar
from growing_networks.work.language import l000_reproduce_g000 as l000
from growing_networks.experiments import g000_grow_when_stuck as g

HERE = Path(__file__).parent
STRATS = sorted((HERE / "strategies").glob("*.json"))


def strategy(name):
    return gnlang.load(HERE / "strategies" / f"{name}.json")


@pytest.mark.parametrize("arm,name", [("plain", "gradient-only"), ("grow", "grow-when-stuck")])
@pytest.mark.parametrize("task", [tasks.AND, tasks.SAME, tasks.DIFFERENT, tasks.OR_THEN_AND], ids=lambda t: t.name)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reproduces_g000_exactly(arm, name, task, seed):
    """Numbers, and the final network bit for bit, equal g000's Python."""
    res = gnlang.run(strategy(name), [task], g.REP, seed, {"steps": g.MAX_STEPS})
    ref, net = l000.reference(task, arm, seed)
    assert {k: res[k] for k in ref} == ref
    assert res["network"] == net.to_dict()


@pytest.mark.parametrize("path", STRATS, ids=lambda p: p.stem)
def test_replay_gives_identical_network(path):
    s = gnlang.load(path)
    seq = [tasks.AND, tasks.SAME, tasks.OR] if s["network"]["layout"] != "single" else [tasks.SAME]
    res = gnlang.run(s, seq, R.SIGNED, 3, {"steps": 3000})
    assert gnlang.replay(res).to_dict() == res["network"]
    assert len(res["trace"]) > 0


def test_replay_has_teeth():
    """Changing one operation in the trace changes the replayed network."""
    res = gnlang.run(strategy("grow-when-stuck"), [tasks.SAME], R.SIGNED, 1, {"steps": 3000})
    bad = copy.deepcopy(res)
    k = next(i for i, t in enumerate(bad["trace"]) if t["op"] == "change_weight")
    bad["trace"][k]["delta"] += 1e-9
    assert gnlang.replay(bad).to_dict() != res["network"]


def test_trace_survives_json():
    res = gnlang.run(strategy("grow-when-stuck"), [tasks.SAME], R.SIGNED, 1, {"steps": 3000})
    back = json.loads(json.dumps({"start": res["start"], "trace": res["trace"]}))
    assert gnlang.replay(back).to_dict() == res["network"]


def test_same_seed_same_run_different_seed_different_run():
    s = strategy("grow-when-stuck")
    a = gnlang.run(s, [tasks.SAME], R.SIGNED, 4, {"steps": 3000})
    b = gnlang.run(s, [tasks.SAME], R.SIGNED, 4, {"steps": 3000})
    c = gnlang.run(s, [tasks.SAME], R.SIGNED, 5, {"steps": 3000})
    assert a["trace"] == b["trace"] and a["trace"] != c["trace"]


def test_bad_strategies_are_refused():
    with pytest.raises(gnlang.StrategyError):
        gnlang.check({"name": "x"})
    with pytest.raises(gnlang.StrategyError):
        gnlang.check({"name": "x", "rules": [{"when": "always", "do": [{"teleport": {}}]}]})
    s = strategy("gradient-only")
    s["rules"].append({"when": {"mystery": 1}, "do": [{"stop": "x"}]})
    with pytest.raises(gnlang.StrategyError):
        gnlang.run(s, [tasks.AND], R.SIGNED, 0, {"steps": 5})


def test_only_the_ten_operations_touch_the_network():
    ops = set()
    for name in ("gradient-only", "grow-when-stuck", "two-tasks-revisit"):
        seq = [tasks.AND, tasks.SAME] if name == "two-tasks-revisit" else [tasks.SAME]
        ops |= {t["op"] for t in gnlang.run(strategy(name), seq, R.SIGNED, 0, {"steps": 2000})["trace"]}
    assert ops <= {"add_node", "remove_node", "add_connection", "remove_connection", "change_weight",
                   "change_bias", "change_plasticity", "introduce_task", "set_current"}


def test_single_layout_score_equals_the_evaluator():
    s = strategy("grow-when-stuck")
    run = gnlang.Run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 300, "passes": 20000})
    run.go()
    want = evaluator.score(run.net, tasks.SAME, R.SIGNED)
    got = run.layout.score(run.net, tasks.SAME)
    assert all(got[k] == want[k] for k in ("score", "mastered", "correct", "questions"))
    # for several tasks the layout reads its own columns; check it against the evaluator on one task there too
    two = gnlang.Run(strategy("two-tasks-revisit"), [tasks.SAME], R.SIGNED, 0, {"steps": 5})
    two.layout = gnlang.Layout("per_task_outputs", [tasks.SAME], R.SIGNED)
    assert two.layout.score(run.net, tasks.SAME)["score"] == want["score"]


@pytest.mark.parametrize("layout", ["per_task_outputs", "task_signal"])
def test_two_tasks_share_one_network(layout):
    s = strategy("two-tasks-revisit")
    s["network"]["layout"] = layout
    s["rules"][-1]["do"][0]["add_node"]["strength"] = {"normal": 1.0}
    res = gnlang.run(s, [tasks.AND, tasks.SAME], R.SIGNED, 0, {"steps": 4000})
    assert gnlang.replay(res).to_dict() == res["network"]
    assert res["mastered"] == 1 and all(v == 1.0 for v in res["final_scores"].values())


def test_generated_strategies_are_valid_run_and_replay():
    for frame, seq in (("single", [tasks.SAME]), ("sequence", [tasks.AND, tasks.SAME])):
        for seed in range(25):
            s = grammar.draw(seed, 6, frame)
            assert grammar.from_genome(s["genome"]) == s
            res = gnlang.run(s, seq, R.SIGNED, seed, {"steps": 300, "passes": 20000})
            assert gnlang.replay(res).to_dict() == res["network"]


def test_generator_is_deterministic_and_counts_are_exact():
    assert grammar.draw(7, 3) == grammar.draw(7, 3)
    H = grammar.header_count("single")
    assert grammar.count_exact(0, "single") == H
    sizes = [grammar.n_variants(f) for f in grammar.FAMILIES if f[0] not in grammar.SEQUENCE_ONLY]
    assert grammar.count_exact(1, "single") == H * sum(sizes)
    assert grammar.count_exact(2, "single") == H * sum(a * b for i, a in enumerate(sizes) for b in sizes[i + 1:])
    # the count is the number of different strategies: count them by brute force for a tiny case
    import itertools
    assert grammar.count_exact(1, "single") == H * sum(
        len(list(itertools.product(*f[2]))) for f in grammar.FAMILIES if f[0] not in grammar.SEQUENCE_ONLY)


def test_attempt_removes_the_surplus_node_and_trace_still_replays():
    """Seed 0 grows two nodes on 'same'; the attempt rule keeps the removal that still masters."""
    res = gnlang.run(strategy("grow-then-prune"), [tasks.SAME], R.SIGNED, 0, {"steps": 5000})
    ops = [t["op"] for t in res["trace"]]
    assert ops.count("add_node") == 2 and ops.count("remove_node") == 1
    assert res["hidden"] == 1 and res["connections"] == 5       # the smallest network for 'same'
    assert gnlang.replay(res).to_dict() == res["network"]


def test_trial_does_not_touch_the_network():
    s = strategy("grow-then-prune")
    run = gnlang.Run(s, [tasks.SAME], R.SIGNED, 0, {"steps": 700})
    run.go()
    before = run.net.to_dict()
    node = run.net.hidden_ids[0]
    run.bound = node
    spec = {"try": [{"remove_node": {"on": "item"}}], "rules": [s["rules"][0]], "steps": 50, "report": "mastered"}
    run.trial(spec, node)
    assert run.net.to_dict() == before


def test_aligned_node_replays():
    res = gnlang.run(strategy("grow-aligned-node"), [tasks.SAME], R.SIGNED, 0, {"steps": 3000})
    assert res["mastered"] == 1 and res["hidden"] == 1
    assert gnlang.replay(res).to_dict() == res["network"]


def test_dual_rail_representation_runs_unchanged():
    """A representation with two input lines per value (true line, false line) needs no change in the language."""
    from growing_networks.core.representations import Representation
    import numpy as np
    class Dual(Representation):
        def inputs(self, task):
            return np.array([[v for x in ins for v in ((1.0, 0.0) if x else (0.0, 1.0))] for ins, _ in task.cases])
    dual = Dual("dual_rail", lambda v: 1.0 if v else -1.0, lambda x: bool(x > 0), "tanh")
    res = gnlang.run(strategy("grow-when-stuck"), [tasks.SAME], dual, 0, {"steps": 3000})
    assert res["start"]["n_inputs"] == 4 and res["mastered"] == 1
    assert gnlang.replay(res).to_dict() == res["network"]


def test_fingerprint_changes_with_content_not_with_key_order():
    s = strategy("grow-when-stuck")
    same = json.loads(json.dumps(s, sort_keys=True))
    assert gnlang.fingerprint(s) == gnlang.fingerprint(same)
    s["rules"][0]["do"][0]["change_weight"]["by"]["times"][0] = -0.4
    assert gnlang.fingerprint(s) != gnlang.fingerprint(same)


def test_table_rng_reproduces_a_seeded_run_when_fed_its_own_numbers():
    """A table that holds the numbers a seeded run would draw gives the same run."""
    import numpy as np
    s = strategy("grow-when-stuck")
    ref = gnlang.run(s, [tasks.SAME], R.SIGNED, 3, {"steps": 3000})
    z = np.random.default_rng(3).normal(0, 1, 4000)
    # the interpreter draws `normal(0, sd)` one at a time in order; the same stream as default_rng(3).normal(0, 1, n)
    got = gnlang.run(s, [tasks.SAME], R.SIGNED, gnlang.TableRNG(z), {"steps": 3000})
    assert got["network"] == ref["network"] and got["steps"] == ref["steps"]


def test_table_rng_runs_out_loudly():
    import pytest
    with pytest.raises(gnlang.StrategyError):
        gnlang.run(strategy("grow-when-stuck"), [tasks.SAME], R.SIGNED, gnlang.TableRNG([0.1]), {"steps": 50})


def test_protect_then_align_family_runs_replays_and_freezes_only_old_dependence():
    s = grammar.build("sequence", (0.5, 0.5, 1.0), [("grow_node", [50, 0.01, 3, 1.0, False]), ("protect_then_align", [-1.0])])
    assert grammar.from_genome(s["genome"]) == s
    gnlang.check(s)
    res = gnlang.run(s, [tasks.SAME, tasks.DIFFERENT], R.SIGNED, 0, {"steps": 3000})
    assert gnlang.replay(res).to_dict() == res["network"]
    assert res["mastered"] == 1 and res["hidden"] >= 2          # the lined-up node arrives with the second task
