"""report2.py [results]: table of the priced-fresh-neuron arm (tag main2); with `results` writes gr007's result (once)."""
import sys
from gr2 import *
K = 'af@0.02@{"screen":1,"trial":60,"lamn":0.1,"ramp":60,"fallback":150,"ngstart":3.0,"nlr":0.05}'
F = {"chain8": ("nested", 8), "nested4": ("nested", 4), "mixed8": ("mixed", 8), "ops8": ("ops", 8)}
tag = sys.argv[2] if len(sys.argv) > 2 else "main2"
res = {}
for f, (fm, n) in F.items():
    R = jload(MYC / f"rows_{tag}_{fm}_{n}.json")
    if not R: continue
    S = sorted(R); r = [R[s][K]["compute"] / R[s]["s1"]["compute"] for s in S]
    rf = [R[s]["fresh_w"]["compute"] / R[s]["s1"]["compute"] for s in S]; rb = [R[s]["b0"]["compute"] / R[s]["s1"]["compute"] for s in S]; ra = [R[s]["a2"]["compute"] / R[s]["s1"]["compute"] for s in S]
    ok = sum(bool(R[s][K]["all_ok"]) for s in S)
    oa = np.median([np.mean([x["open_a"] for x in R[s][K]["stages"][1:]]) for s in S]); nn = np.median([np.mean([x["n_new"] for x in R[s][K]["stages"][1:]]) for s in S])
    print(f"{f:8s} seeds {len(S)} priced-fresh ratio_s1 {np.median(r):.2f} ({min(r):.2f}-{max(r):.2f}) below1 {sum(x<1 for x in r)}/{len(r)} right {ok}/{len(S)}  | fresh_w {np.median(rf):.2f}  a2 {np.median(ra):.2f}  b0 {np.median(rb):.2f} | open answer gates per later task {oa:.1f}, fresh neurons kept per later task {nn:.1f}")
    res[f"P_{f}"] = {"ratio_s1": r}
if len(sys.argv) > 1 and sys.argv[1] == "results":
    sys.path.insert(0, str(Path(HERE0).parents[2] / "swarm")); import protocol
    e = protocol.report("gr007-price-fresh-neurons-too", {"arms": res}, notes="Seeds 200-209, ratio to S1 paired by seed. See swarm/agents/gatedreuse/handoff.md.", agent="gatedreuse")
    print(e["verdict"], [p.get("verdict") for p in e["judge"].get("parts", [e["judge"]])])
