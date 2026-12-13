"""report.py [table|register-results]: table of all main rows; with `results`, writes the registered experiments' results (once)."""
import sys, glob, re
from gr import *

S = '{"screen":1,"trial":25}'
NAMES = {f"af@0.002@{S}": "A", f"af@0.008@{S}": "A2", f"af@0.03@{S}": "B", f"gf@0.002@{S}": "H", f"gf@0.03@{S}": "H3", "ac@0.002": "AC"}
FIXED = ["fresh_w", "a2", "b0"]
FAMS = {"chain8": ("nested", 8), "ops8": ("ops", 8), "mixed8": ("mixed", 8), "nested4": ("nested", 4)}


def rows(fm, n): return jload(MYC / f"rows_main_{fm}_{n}.json")


def ok_of(r): return bool(r.get("all_ok", r.get("ok")))


def ratio(R, k, base="s1"): return [R[s][k]["compute"] / R[s][base]["compute"] for s in sorted(R) if k in R[s] and base in R[s]]


def open_counts(R, k):
    """(answers open, hidden open) per later task, mean within a run, one number per seed; share of the answer neurons of all old tasks (from a2's stage records)."""
    a_, h_, sh = [], [], []
    for s in sorted(R):
        if k not in R[s]: continue
        st = R[s][k]["stages"][1:]
        if not st: continue
        a_.append(np.mean([x["open_a"] for x in st])); h_.append(np.mean([x["open_h"] for x in st]))
        if "a2" in R[s] and len(R[s]["a2"]["stages"]) == len(R[s][k]["stages"]):
            den = [max(x["n_read_ans"], 1) for x in R[s]["a2"]["stages"][1:]]
            sh.append(np.mean([(x["open_a"]) / d for x, d in zip(st, den)]))
    return a_, h_, sh


def table():
    out = []
    for f in sorted(glob.glob(str(MYC / "rows_main_*.json")), key=lambda p: (re.match(r".*_(\w+?)_(\d+)\.json", p).group(1), int(re.match(r".*_(\w+?)_(\d+)\.json", p).group(2)))):
        m = re.match(r".*rows_main_(\w+?)_(\d+)\.json", f); fm, n = m.group(1), int(m.group(2)); R = rows(fm, n)
        ks = [k for k in FIXED if all(k in R[s] for s in R)] + [k for k in NAMES if all(k in R[s] for s in R)]
        for k in ks:
            r = ratio(R, k); rf = ratio(R, k, "fresh_w"); nm = NAMES.get(k, k)
            ok = sum(ok_of(R[s][k]) for s in R)
            a_, h_, sh = open_counts(R, k) if k in NAMES else ([], [], [])
            g = f"open per later task: answers {np.median(a_):.1f}, hidden {np.median(h_):.1f}" + (f", share of old answers {np.median(sh):.2f}" if sh else "") if a_ else ""
            out.append(f"{fm:7s}{n:3d} {nm:8s} seeds {len(r):2d} ratio_s1 {np.median(r):6.2f} ({min(r):.2f}-{max(r):.2f}) below1 {sum(x<1 for x in r):2d}  vs fresh_w {np.median(rf):5.2f}  all-right {ok}/{len(R)}  {g}")
    return "\n".join(out)


def best_fixed(R):
    """fixed way with the lowest median ratio to S1 in this family; returns (name, per-seed compute dict)"""
    c = {k: np.median(ratio(R, k)) for k in FIXED if all(k in R[s] for s in R)}
    k = min(c, key=c.get); return k


def results():
    res = {}; sc = {}
    for fam, (fm, n) in FAMS.items():
        sc[fam] = rows(fm, n)
    arms1 = {}
    for cfg in ("A", "A2", "B"):
        k = [x for x, v in NAMES.items() if v == cfg][0]
        for fam, R in sc.items(): arms1[f"{cfg}_{fam}"] = {"open_share": open_counts(R, k)[2]}
    res["gr001-gates-open-by-family"] = {"arms": {a: v for a, v in arms1.items() if a.split("_")[0] in ("A", "A2", "B") and a.split("_")[1] in ("chain8", "ops8")}}
    for exp, cfg in (("gr002-ratio-low-cost-per-gate", "A"), ("gr003-ratio-high-cost-per-gate", "B")):
        k = [x for x, v in NAMES.items() if v == cfg][0]
        res[exp] = {"arms": {f"{cfg}_{fam}": {"ratio_s1": ratio(R, k)} for fam, R in sc.items()}}
    arms = {}
    for cfg in ("A", "A2", "B"):
        k = [x for x, v in NAMES.items() if v == cfg][0]
        seeds = sorted(set.intersection(*[set(R) for R in sc.values()]))
        arms[cfg] = {"worst_family_ratio_s1": [max(R[s][k]["compute"] / R[s]["s1"]["compute"] for R in sc.values()) for s in seeds]}
    res["gr004-no-single-cost-works"] = {"arms": arms}
    arms = {}
    for fam, R in sc.items():
        bk = best_fixed(R); cands = [k for k in NAMES if all(k in R[s] for s in R)]
        bg = min(cands, key=lambda k: np.median(ratio(R, k)))
        arms[fam] = {"ratio_to_best_fixed": [R[s][bg]["compute"] / R[s][bk]["compute"] for s in sorted(R)]}
        arms[fam]["_best_gated"] = NAMES[bg]; arms[fam]["_best_fixed"] = bk
    res["gr005-against-best-fixed-way"] = {"arms": arms}
    R = sc["nested4"]; kH = [x for x, v in NAMES.items() if v == "H"][0]; kA = [x for x, v in NAMES.items() if v == "A"][0]
    res["gr006-hidden-neurons-nested-brackets"] = {"arms": {"H_nested4": {"ratio_s1": ratio(R, kH)}, "A_nested4": {"ratio_s1": ratio(R, kA)}, "fresh_w_nested4": {"ratio_s1": ratio(R, "fresh_w")}}}
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "results":
        sys.path.insert(0, str(Path(HERE0).parents[2] / "swarm")); import protocol
        for k, v in results().items():
            for a in v["arms"].values():
                for kk in [x for x in a if x.startswith("_")]: a.pop(kk)
            e = protocol.report(k, v, notes="Seeds 200-209, ratios paired by seed against S1 (decide's tuned separate networks) unless stated. See swarm/agents/gatedreuse/handoff.md.", agent="gatedreuse")
            print(k, e["verdict"], [p.get("verdict") for p in e["judge"].get("parts", [e["judge"]])])
    else:
        print(table())
