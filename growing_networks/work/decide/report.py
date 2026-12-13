"""Write the five registered experiments' results (once) from cache/rows_main_*.json."""
import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
from dh import *

R = lambda fm, n: jload(CACHE / f"rows_main_{fm}_{n}.json")


def seeds_of(rows, *rules): return [s for s in sorted(rows) if all(r in rows[s] for r in rules)]


def ratio(fm, n, rule, base):
    rows = R(fm, n); ss = seeds_of(rows, rule, base); return [rows[s][rule]["compute"] / rows[s][base]["compute"] for s in ss]


def reuse_share(fm, n, rule):
    rows = R(fm, n); out = []
    for s in seeds_of(rows, rule):
        st = rows[s][rule]["stages"][1:]; out.append(sum(x["mode"] in ("ans", "all") for x in st) / max(len(st), 1))
    return out


def pq(fm, n, rule, key):
    rows = R(fm, n); out = []
    for s in seeds_of(rows, rule, "s1"):
        a, b = rows[s][rule], rows[s]["s1"]
        out.append(np.mean(list(a["per_question"].values())) / np.mean(list(b["per_question"].values())) if key == "pq" else a["memory"] / b["memory"])
    return out


res = {}
res["d001-two-extremes-one-code-base"] = {"arms": {
    "shared_nested4": {"ratio_s7": ratio("nested", 4, "shared", "s7")}, "shared_ops4": {"ratio_s7": ratio("ops", 4, "shared", "s7")},
    "shared_ops8": {"ratio_s7": ratio("ops", 8, "shared", "s7")}, "fresh_ops4": {"ratio_s7": ratio("ops", 4, "fresh_w", "s7")},
    "fresh_ops8": {"ratio_s7": ratio("ops", 8, "fresh_w", "s7")}}}
B = sys.argv[1] if len(sys.argv) > 1 else "b"       # the rule named b in the registration
arms = {}
for fm, n in [("ops", 4), ("ops", 8), ("ops", 16), ("nested", 4), ("mixed", 4), ("mixed", 8), ("mixed", 16)]:
    arms[f"b_{fm}{n}"] = {"ratio_s1": ratio(fm, n, "b", "s1")}
res["d002-hybrid-ratio-as-tasks-added"] = {"arms": arms}
res["d003-what-did-it-choose"] = {"arms": {"b_nested4": {"share_of_stages_reusing": reuse_share("nested", 4, "b")},
                                            "b_ops4": {"share_of_stages_reusing": reuse_share("ops", 4, "b")}}}
res["d004-cost-per-question-and-memory"] = {"arms": {f"b_{fm}8": {"per_question_ratio": pq(fm, 8, "b", "pq"), "memory_ratio": pq(fm, 8, "b", "mem")} for fm in ("ops", "mixed")}}
res["d005-freezing-against-lessons"] = {"arms": {"open_nested4": {"ratio_s1": ratio("nested", 4, "open", "s1")}, "b_nested4": {"ratio_s1": ratio("nested", 4, "b", "s1")},
                                                  "open_mixed8": {"ratio_s1": ratio("mixed", 8, "open", "s1")}, "b_mixed8": {"ratio_s1": ratio("mixed", 8, "b", "s1")}}}
notes = {k: "Rule b exactly as registered (no later changes). Rules bcap (reuse only if 1.5 times better in the trial, abandoned after 400 steps), fresh_w, a, a2, c, open are reported in swarm/agents/decide/handoff.md. Ratios paired by seed, seeds 200-209; S1 = same code, one hidden layer per task tuned on seeds 100-103; S7 = round seven's tuned two-layer separate networks." for k in res}
notes["d001-two-extremes-one-code-base"] = "shared = round seven's learner re-run in this code (same seeds 200-209, so it reproduces round seven's table exactly); fresh = rule fresh_w (fresh protected block per task, grown by the stall rule, with a short warm-up on 32 questions). ratio_s7 = against round seven's tuned separate networks."
if __name__ == "__main__":
    for k, v in res.items():
        e = protocol.report(k, v, notes=notes[k], agent="decide"); print(k, e["verdict"], [p.get("verdict") for p in e["judge"].get("parts", [e["judge"]])])
