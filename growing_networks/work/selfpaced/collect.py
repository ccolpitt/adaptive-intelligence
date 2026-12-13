"""collect.py sp001|sp002|sp003|sp005 [--report]: tables from the json rows, and (with --report) writes the registered verdict once."""
import sys, json
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT))
which = sys.argv[1]
rows = json.loads((HERE / f"{which}.json").read_text()) if which not in ("sp004", "sp007") else {}
IDS = {"sp004": "sp004-different-operations-family", "sp001": "sp001-selfpaced-vs-laid-out", "sp002": "sp002-cheap-slip-noticing", "sp007": "sp007-same-network-laid-out-practice", "sp006": "sp006-impossible-task-give-up", "sp003": "sp003-useless-and-too-hard-tasks", "sp005": "sp005-three-ratios-ladder"}
by = {}
for k, r in rows.items():
    by.setdefault(r["arm"], []).append(r)
med = np.median
BR = ["B1", "B2", "B3", "B4"]
arms = {}
if which in ("sp001", "sp002"):
    for a, rs in by.items():
        rs = sorted(rs, key=lambda r: r["seed"])
        d = dict(work=[r["work"] for r in rs], solved=[int(r["solved"]) for r in rs], slips=[r["slips"] for r in rs], steps=[r["steps"] for r in rs])
        if "test_work" in rs[0]:
            d["test_share"] = [r["test_work"] / r["work"] for r in rs]
        arms[a] = d
        print(f"{a:18s} solved {sum(d['solved'])}/{len(rs)} work median {med(d['work'])/1e9:.2f} bn (range {min(d['work'])/1e9:.2f} to {max(d['work'])/1e9:.2f}) slips median {med(d['slips']):.0f} steps median {med(d['steps']):.0f}" + (f" test share {med(d['test_share']):.3f}" if "test_share" in d else ""))
    if "chooser_lp" in by:
        ref = {r["seed"]: r["work"] for r in by["chooser_lp"]}
    for ref_name in ("sp_base",):
        if ref_name in by:
            base = {r["seed"]: r["work"] for r in by[ref_name]}
            for a, rs in by.items():
                q = [r["work"] / base[r["seed"]] for r in rs if r["seed"] in base]
                print(f"   {a} / {ref_name}: paired median {med(q):.2f}, lower in {sum(x < 1 for x in q)} of {len(q)}")
    for a, rs in by.items():
        if "learned_order" in rs[0] and a.startswith(("sp", "chooser")):
            pos = {}
            for r in rs:
                for i, t in enumerate(r["learned_order"]): pos.setdefault(t, []).append(i)
            print("   order (mean position)", a, [t for t, _ in sorted(pos.items(), key=lambda kv: np.mean(kv[1]))])
elif which == "sp003":
    for a, rs in by.items():
        d = dict(work=[r["work"] for r in rs], solved=[int(r["solved"]) for r in rs], H_end=[r["H_end"] for r in rs])
        d["share_copy"] = [r["task_work"].get("copy_one_more", 0) / r["work"] for r in rs]
        d["share_random"] = [r["task_work"].get("random_equal", 0) / r["work"] for r in rs]
        d["bracket_learned"] = [int(not any(t in BR for t in r["wrong_at_end"]) and not any(t in BR for t in r["parked"])) for r in rs]
        d["growth_on_bracket"] = [float(np.mean([g["focus"] in BR for g in r["growths"]])) if r["growths"] else 0.0 for r in rs]
        d["n_growths"] = [r["n_growths"] for r in rs]
        d["random_parked"] = [int("random_equal" in r["parked"]) for r in rs]
        d["random_right_at_end"] = [int("random_equal" not in r["wrong_at_end"] and "random_equal" in r["learned_order"]) for r in rs] if a != "plain_grow" else [0] * len(rs)
        arms[a] = d
        print(a, {k: (round(float(med(v)), 3)) for k, v in d.items()}, "solved", sum(d["solved"]), "of", len(rs))
elif which == "sp006":
    for a, rs in by.items():
        rs = sorted(rs, key=lambda r: r["seed"])
        d = dict(work=[r["work"] for r in rs], H_end=[r["H_end"] for r in rs], steps=[r["steps"] for r in rs])
        d["share_hard"] = [r["task_work"].get("coinflip_B3", 0) / r["work"] for r in rs]
        d["parked"] = [int("coinflip_B3" in r["parked"]) for r in rs]
        d["ladder_ok"] = [int(not [t for t in r["wrong_at_end"] if t != "coinflip_B3"]) for r in rs]
        d["solved"] = [int(r["solved"]) for r in rs]
        arms[a] = d
        print(a, {k: round(float(med(v)), 3) for k, v in d.items()}, "ladder_ok", sum(d["ladder_ok"]), "of", len(rs))
elif which == "sp005":
    sep = json.loads((HERE / "fresh_w_ladder.json").read_text())
    from sp import ORDER
    d = dict(learn_ratio=[], answer_ratio=[], memory_ratio=[], solved=[], learn_ratio_conn=[], H_end=[])
    for r in sorted(by["sp_grow"], key=lambda r: r["seed"]):
        s = sep[str(r["seed"])]["fresh_w"]
        d["learn_ratio"].append(r["work"] / s["compute"]); d["learn_ratio_conn"].append(r["work_conn"] / s["compute"])
        d["answer_ratio"].append(sum(r["answer_conn"].values()) / sum(s["per_question"].values()))
        d["memory_ratio"].append(r["params"] / s["memory"]); d["solved"].append(int(r["solved"])); d["H_end"].append(r["H_end"])
    arms["sp_grow"] = d
    print({k: (round(float(med(v)), 2), round(float(min(v)), 2), round(float(max(v)), 2)) for k, v in d.items()})
if which == "sp007":
    r = json.loads((HERE / "abl_eval_16.json").read_text())
    for a in ("fixed_all", "fixed_slip", "sp_fix", "sp_grow"):
        v = sorted([x for x in r.values() if x["arm"] == a], key=lambda x: x["seed"])
        arms[a] = dict(learn_ratio=[x["work_conn"] / x["sep_compute"] for x in v], solved=[int(x["solved"]) for x in v], slips=[x["slips"] for x in v], H_end=[x["H_end"] for x in v])
        print(a, {k: (round(float(med(x)), 2), round(float(min(x)), 2), round(float(max(x)), 2)) for k, x in arms[a].items()})
if which == "sp004":
    for n in (4, 8, 16):
        r = sorted(json.loads((HERE / f"unrel_eval_{n}.json").read_text()).values(), key=lambda v: v["seed"])
        arms[f"n{n}"] = dict(learn_ratio=[v["work_conn"] / v["sep_compute"] for v in r], solved=[int(v["solved"] and not v["parked"]) for v in r],
                             answer_ratio=[sum(v["answer_conn"].values()) / sum(v["sep_C"]) for v in r], memory_ratio=[v["params"] / v["sep_params"] for v in r], H_end=[v["H_end"] for v in r])
        print(n, {k: (round(float(med(v)), 2), round(float(min(v)), 2), round(float(max(v)), 2)) for k, v in arms[f"n{n}"].items()})
if "--report" in sys.argv:
    from swarm import protocol
    e = protocol.report(IDS[which], {"arms": arms}, agent="selfpaced")
    print(e["verdict"], e["judge"])
