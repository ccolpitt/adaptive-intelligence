"""Aggregate rows_*.json into results (judged by the registered predictions), and write results_summary.json. Usage: report.py EXP [--post]"""
import sys, os, json, statistics as st
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
H = os.path.dirname(os.path.abspath(__file__))
IDS = dict(e1="nh001-one-program-32-tables", e2="nh002-one-program-brackets", e3="nh003-grown-from-small-sums", e4="nh004-silent-neurons-timed")
exp = sys.argv[1]; rows = json.load(open(f"{H}/rows_{exp}.json")); R = [rows[k] for k in sorted(rows)]
m = lambda f: [f(r) for r in R]
mean = lambda v: sum(v) / len(v)
if exp == "e3":
    arms = {a: dict(heldback_right=[r[a]["heldback_right"] for r in R], train_right=[r[a]["train_right"] for r in R], H=[r[a]["H"] for r in R],
                    ledger=[r[a]["ledger"] for r in R]) for a in R[0]}
else:
    def be(r):
        sav = mean(r["ans_sep"]) - mean(r["ans_shared"]); extra = r["ledger"] - r["sep_ledger"]
        return None if sav <= 0 or extra <= 0 else extra / sav
    sh = dict(all_right=m(lambda r: float(r["all_ok"])), H=m(lambda r: r["H"]),
              learn_ratio_ledger=m(lambda r: r["ledger"] / r["sep_ledger"]), learn_ratio_ledger_vs_sepfull=m(lambda r: r["ledger"] / r["sepf_ledger"]),
              learn_ratio_seconds=m(lambda r: r["seconds"] / r["sep_seconds"]),
              memory_ratio=m(lambda r: r["params"] / r["sep_params"]), memory_ratio_vs_sepfull=m(lambda r: r["params"] / r["sepf_params"]),
              answer_ratio=m(lambda r: mean([a / b for a, b in zip(r["ans_shared"], r["ans_sep"])])),
              answer_seconds_ratio_small=m(lambda r: r["time"]["small"]["skip"] / r["time"]["small"]["sep"]),
              answer_seconds_ratio_big=m(lambda r: r["time"]["big"]["skip"] / r["time"]["big"]["sep"]),
              skip_over_full_small=m(lambda r: r["time"]["small"]["skip"] / r["time"]["small"]["full"]),
              skip_over_full_big=m(lambda r: r["time"]["big"]["skip"] / r["time"]["big"]["full"]),
              open_frac_mean=m(lambda r: mean(r["open_frac"])), breakeven_questions=m(be))
    sep = dict(all_right=m(lambda r: float(r["sep_ok"])), H=m(lambda r: r["sep_H"]), sepfull_all_right=m(lambda r: float(r["sepf_ok"])), sepfull_H=m(lambda r: r["sepf_H"]))
    arms = dict(shared=sh, sep=sep)
res = dict(arms=arms)
def summ(v):
    v = [x for x in v if x is not None]
    return None if not v else dict(median=st.median(v), min=min(v), max=max(v), n=len(v))
summary = {a: {k: summ(v) for k, v in d.items()} for a, d in arms.items()}
json.dump(dict(results=res, summary=summary), open(f"{H}/results_{exp}.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
if "--post" in sys.argv:
    e = protocol.report(IDS[exp], res, notes=f"{len(R)} runs, seeds 200-209; summary in growing_networks/work/nohands/results_{exp}.json", agent="nohands")
    print(e["verdict"], e["judge"])
