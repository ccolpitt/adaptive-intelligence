"""analyse2.py : random-block control (call005), answers-only variant (call004), verdicts, and the lists the handoff needs.   20261216"""
import sys, os, json, io, contextlib, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "stepping")); sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "swarm"))
import numpy as np
import protocol


def run_analyse(fr, ff, fo, fc, pre):
    ns = {"__file__": os.path.join(HERE, "analyse.py")}
    old = sys.argv; sys.argv = ["analyse.py", fr, ff, fo, fc, pre]
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(open(os.path.join(HERE, "analyse.py")).read(), "analyse.py", "exec"), ns)
    sys.argv = old
    return ns


NR = run_analyse("rows_R.jsonl", "rows_F.jsonl", "rows_O.jsonl", "rows_chains.jsonl", "out")
NS = run_analyse("rows_S.jsonl", "none", "none", "none", "outS")
Q = NR["Q"]
med = np.median
out = []; P = out.append


def zrows(fn):
    z = collections.defaultdict(dict)
    for l in open(fn):
        r = json.loads(l); z[(r["parent"], r["child"])][r["seed"]] = r
    return z


def with_z(N, fz, name):
    Rr = N["R"]; Z = zrows(fz); meas = [r for r in Rr.values() if not r["floor"]]
    rz, bz, inf, infboth, zlt = [], [], 0, 0, []
    byl = {}
    for r in meas:
        k = r["key"]; zs = Z.get(k)
        if not zs or len(zs) < 3: continue
        seeds = [s for s in r["seeds"] if s in zs]
        ez = med([zs[s]["E"] for s in seeds]); ra = r["A"]["E"]
        ratio_z = ez / ra; rz.append(ratio_z); bz.append(r["ratio_B"] - ratio_z)
        # paired: B arm vs Z arm on the same starts
        arms = N["load"]("rows_R.jsonl" if name == "R" else "rows_S.jsonl")[k]
        b_lt_z = float(np.mean([arms["B"][s]["E"] < zs[s]["E"] for s in seeds]))
        informs_z = bool(r["ratio_B"] < 0.8 and r["ratio_B"] < ratio_z - 0.1 and b_lt_z >= 0.75)
        inf += informs_z; infboth += bool(informs_z and r["informs"])
        byl[k] = dict(ratio_z=ratio_z, b_lt_z=b_lt_z, informs_z=informs_z, both=bool(informs_z and r["informs"]))
    P("## %s: variant %s with the random-block control (links measurable: %d)" % (name, name, len(rz)))
    P("median ratio Z/A (random untaught block of the parent's size first / nothing first): %.2f; B/A %.2f; C/A %.2f" % (med(rz), med([r["ratio_B"] for r in meas]), med([r["ratio_C"] for r in meas])))
    P("median of (B/A minus Z/A) (negative: the parent helps more than a random block): %.2f; links where the parent beats the random block as 'informs' would (B/A<0.8, at least 0.1 below Z/A, B fewer than Z on 3/4 of starts): %d; beating both the unrelated task and the random block: %d" % (med(bz), inf, infboth))
    P("links informs against both: %s" % [("%s->%s" % k) for k, v in byl.items() if v["both"]])
    return rz, bz, byl


rzR, bzR, byR = with_z(NR, "rows_Z.jsonl", "R")
rzS, bzS, byS = with_z(NS, "rows_ZS.jsonl", "S")
# ---- verdicts
res1 = json.load(open("out_results.json"))
resS = json.load(open("outS_results.json"))
measS = [r for r in NS["R"].values() if not r["floor"]]
resS["arms"]["links"]["ratio_C_over_A"] = [r["ratio_C"] for r in measS]
resS["arms"]["links"]["informs"] = [float(r["informs"]) for r in measS]
res5 = {"arms": {"links": {"ratio_Z_over_A": rzR, "ratio_B_minus_Z": bzR}}}
resS_ = resS
reg = {r["id"]: r for r in protocol._read(protocol.RECORDS) if r.get("type") == "registered" and r.get("agent") == "callon"}
v = {}
v["call001-reading-two-arm"] = protocol.judge(reg["call001-reading-two-arm"]["prediction"], res1)
v["call002-snowball-chains"] = protocol.judge(reg["call002-snowball-chains"]["prediction"], res1)
p3 = reg["call003-reading-controls"]["prediction"]
parts = []
for p in p3["all"]:
    if p["is"] == "=":
        vals = [x for x in res1["arms"]["links"]["durability_R"] if x is not None]
        parts.append({"verdict": "supported" if float(np.median(vals)) == 1.0 else "refuted", "left": float(np.median(vals)), "right": 1.0, "note": "the registered operator '=' is not in the judge; computed by hand"})
    else: parts.append(protocol.judge(p, res1))
vs = {x["verdict"] for x in parts}
v["call003-reading-controls"] = {"verdict": "refuted" if "refuted" in vs else "inconclusive" if "inconclusive" in vs else "supported", "parts": parts}
v["call004-answers-only"] = protocol.judge(reg["call004-answers-only"]["prediction"], resS)
v["call005-random-block-control"] = protocol.judge(reg["call005-random-block-control"]["prediction"], res5)
P("\n## verdicts computed by the judge (protocol.judge)")
for k, x in v.items(): P(k + " " + json.dumps(x, default=str))
json.dump(dict(verdicts=v, res=dict(R=res1, S=resS, Z=res5)), open("verdicts.json", "w"), indent=1, default=str)
open("out2_summary.txt", "w").write("\n".join(out))
print("\n".join(out))
