"""report.py: turn rows_*.json into the measures of op001..op005, print tables, and (with --post) write each result once."""
import sys, os, json, statistics as st
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol
import op, exp
H = os.path.dirname(os.path.abspath(__file__))
load = lambda w: json.load(open(f"{H}/rows_{w}.json"))
NQ = {}
for w in ("brackets", "ladder", "chain"):
    tasks, *_ = op.build_menu(exp.SETS[w])
    for t in tasks: NQ[t["name"]] = len(t["x"])
    for t in tasks: NQ[w + ":" + t["name"]] = t


def measures(r, a, w):
    f = r["arms"][a]; s = r["sep"]; names = exp.SETS[w]; K = r["K"]
    amort = {}
    for n in names:                                       # switches computed once for all of a task's questions
        q = NQ[n]; amort[n] = f["ans_cost"][n] - ((K * f["H"]) if a != "no_switches" else 0) * (1 - 1 / q)
    m = dict(all_right=float(f["all_ok"]), n_right=f["n_right"], H=f["H"],
             learn_ratio_formula=f["ledger_total"] / s["ledger_total"], learn_ratio_seconds=f["seconds"] / s["seconds"],
             memory_ratio=f["params"] / s["params"], memory_ratio_no_gate=f["params_no_gate"] / s["params"],
             expo_new=sum(f["expo"].get(n, 0) * NQ[n] for n in names), expo_all=f["expo_all"],
             expo_ratio=sum(f["expo"].get(n, 0) * NQ[n] for n in names) / sum(s["expo"][n] * NQ[n] for n in names),
             showings_per_question_mean=st.mean(f["expo"].get(n, 0) for n in names),
             answer_each=st.mean(f["ans_cost"][n] for n in names), answer_amort=st.mean(amort.values()),
             answer_ratio_each=st.mean(f["ans_cost"][n] / s["ans_cost"][n] for n in names),
             answer_ratio_amort=st.mean(amort[n] / s["ans_cost"][n] for n in names),
             open_share=st.mean(f["open"][n] / max(1, f["H"]) for n in names), seconds=f["seconds"], ledger=f["ledger_total"])
    if a == "full":
        m.update(reload_identical=float(f["reload_identical"]), reload_all_right=float(f["reload_all_right"]),
                 answer_sec_ratio=st.mean(f["ans_sec"][n] / s["ans_sec"][n] for n in names), answer_sec=st.mean(f["ans_sec"].values()))
    return m


def sepm(r, w):
    s = r["sep"]; names = exp.SETS[w]
    return dict(all_right=float(s["all_ok"]), H=sum(s["H"].values()), seconds=s["seconds"], ledger=s["ledger_total"], params=s["params"],
                expo_new=sum(s["expo"][n] * NQ[n] for n in names), expo_all=s["expo_all"], showings_per_question_mean=st.mean(s["expo"][n] for n in names),
                answer_each=st.mean(s["ans_cost"].values()), answer_sec=st.mean(s["ans_sec"].values()))


def arms_of(w):
    R = load(w); keys = sorted(R); out = {}
    for a in exp.ARMS:
        out[a] = {}
        for k in keys:
            for mk, v in measures(R[k], a, w).items(): out[a].setdefault(mk, []).append(v)
    out["sep"] = {}
    for k in keys:
        for mk, v in sepm(R[k], w).items(): out["sep"].setdefault(mk, []).append(v)
    return out


def summ(v): return dict(median=st.median(v), min=min(v), max=max(v), n=len(v))


def per_task(w):
    R = load(w); names = exp.SETS[w]; rows = {}
    for n in names:
        rows[n] = dict(full=st.median(R[k]["arms"]["full"]["expo"].get(n, 0) for k in R), sep=st.median(R[k]["sep"]["expo"][n] for k in R), q=NQ[n],
                       open=st.median(R[k]["arms"]["full"]["open"][n] for k in R))
    return rows


if __name__ == "__main__":
    allres = {}
    for w in ("brackets", "ladder", "chain"):
        if not os.path.exists(f"{H}/rows_{w}.json"): continue
        A = arms_of(w); allres[w] = A
        print("=====", w, "runs", len(load(w)))
        for a, d in A.items(): print(a, {k: round(summ(v)["median"], 3) for k, v in d.items()})
        print("per task median showings of each question (full, sep), questions, open neurons:", per_task(w))
    out = {}
    if "brackets" in allres: out["op001-one-program-brackets"] = dict(arms=allres["brackets"])
    if "ladder" in allres: out["op002-one-program-ladder16"] = dict(arms=allres["ladder"])
    if "chain" in allres: out["op003-one-program-counting-chain"] = dict(arms=allres["chain"])
    if os.path.exists(f"{H}/rows_chain_shuffled.json") and "chain" in allres:
        S = load("chain_shuffled"); C = load("chain"); ks = sorted(S)
        nm = exp.SETS["chain"]
        sh = [sum(S[k]["arms"]["given_order"]["expo"][n] * NQ[n] for n in nm) for k in ks]
        co = [sum(C[k]["arms"]["given_order"]["expo"][n] * NQ[n] for n in nm) for k in ks]
        out["op004-chain-order-vs-shuffled"] = dict(arms=dict(shuffled=dict(expo_new=sh, all_right=[float(S[k]["arms"]["given_order"]["all_ok"]) for k in ks]),
                                                             chain_order=dict(expo_new=co)), orders=[S[k]["order"] for k in ks])
        print("chain order expo", co, "shuffled", sh)
    if "ladder" in allres and "brackets" in allres:
        ab = {a: dict(ladder_learn_formula=allres["ladder"][a]["ledger"], ladder_answer_amort=allres["ladder"][a]["answer_amort"],
                      brackets_learn_formula=allres["brackets"][a]["ledger"], brackets_answer_amort=allres["brackets"][a]["answer_amort"],
                      ladder_all_right=allres["ladder"][a]["all_right"], brackets_all_right=allres["brackets"][a]["all_right"]) for a in exp.ARMS}
        out["op005-pieces-taken-out"] = dict(arms=ab)
    json.dump(out, open(f"{H}/results.json", "w"), indent=0)
    if "--post" in sys.argv:
        for i, res in out.items():
            e = protocol.report(i, {"arms": res["arms"]}, notes="rows in growing_networks/work/oneprogram/rows_*.json; summary results.json; write-up swarm/agents/oneprogram/handoff.md", agent="oneprogram")
            print(i, e["verdict"], json.dumps(e["judge"])[:400])
