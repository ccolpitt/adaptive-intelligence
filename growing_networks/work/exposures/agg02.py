"""Aggregate results/ex02.jsonl: per arm and task, median showings over starts (not learned = infinity)."""
import json, sys, math, statistics
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tasks30


def load(path):
    rows = [json.loads(l) for l in open(path)]
    for r in rows:     # a start that is already right before any showing is luck, not learning: count one showing of each question
        if r["ok"] and r["exp"] == 0:
            r["exp"] = r["questions"]; r["exp_incl_checks"] = r["questions"]; r["showings"] = 1.0
            r["luck_start"] = True
    return rows


def table(rows, key="showings"):
    T = {}
    for r in rows:
        T.setdefault((r["arm"], r["task"]), []).append(r)
    out = {}
    for k, rs in T.items():
        vals = [r[key] if r["ok"] else math.inf for r in rs]
        out[k] = {"median": statistics.median(vals), "learned": sum(r["ok"] for r in rs), "n": len(rs),
                  "hidden": rs[0]["hidden"], "flops": statistics.median([r["flops"] if r["ok"] else math.inf for r in rs])}
    return out


def main(path=HERE / "results" / "ex02.jsonl", outname="ex02.judge.json"):
    rows = load(path)
    arms = []
    for r in rows:
        if r["arm"] not in arms:
            arms.append(r["arm"])
    S = table(rows, "showings")
    E = table(rows, "exp")
    EC = table(rows, "exp_incl_checks")
    res = {"arms": {}}
    print("%-14s %6s %6s %6s | %s" % ("arm", "medratio", "learnd", "ratioF", "ratio exposures incl checks"))
    for a in arms:
        if a == "control":
            continue
        rat, ratE, ratC, ratF = [], [], [], []
        lrn = 0
        for t in tasks30.ALL:
            c, x = S.get(("control", t)), S.get((a, t))
            if not c or not x:
                continue
            f = lambda n, d: (n / d if math.isfinite(n) and math.isfinite(d) and d > 0 else (None if not math.isfinite(n) else 0.0))
            rat.append(f(x["median"], c["median"]) if math.isfinite(c["median"]) else None)
            ratE.append(f(E[(a, t)]["median"], E[("control", t)]["median"]) if math.isfinite(E[("control", t)]["median"]) else None)
            ratC.append(f(EC[(a, t)]["median"], EC[("control", t)]["median"]) if math.isfinite(EC[("control", t)]["median"]) else None)
            ratF.append(f(x["flops"], c["flops"]) if math.isfinite(c["flops"]) else None)
            lrn += x["learned"] >= 3
        inf = float("inf")
        m = lambda L: statistics.median([inf if v is None else v for v in L]) if L else None
        print("%-14s %8.3f %4d/30 %6.2f | %.3f" % (a, m(rat), lrn, m(ratF), m(ratC)))
        res["arms"][a] = {"median_ratio_showings": rat, "median_ratio_exposures_incl_checks": ratC,
                          "median_ratio_flops": ratF, "tasks_learned_of_30": [lrn]}
    json.dump(res, open(HERE / "results" / outname, "w"))
    return S, E, EC


if __name__ == "__main__":
    main()
