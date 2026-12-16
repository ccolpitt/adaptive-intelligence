import json, statistics as st, sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm"); sys.dont_write_bytecode = True
import protocol
r1 = json.load(open("bench1_raw.json"))
def ratios(w, p, v): return [a / b for a, b in zip(r1[f"{w}|{p}|{v}"], r1[f"{w}|100|dense_full"])]
res1 = {"arms": {"gather_rows": {"ratio_n128_open10": ratios(128, 10, "gather_rows"), "ratio_n4096_open5": ratios(4096, 5, "gather_rows")},
                  "contiguous_slice": {"ratio_n128_open10": ratios(128, 10, "contiguous_slice")},
                  "csr_unstructured": {"ratio_n4096_open5": ratios(4096, 5, "csr_unstructured")}}}
b2 = json.load(open("bench2_results.json")); b3 = json.load(open("bench3_results.json"))
res2 = {"arms": {k: v for k, v in b2.items() if k != "raw"}}; res3 = {"arms": {k: v for k, v in b3.items() if k != "raw"}}
for i, res in (("hw01-layer-operations-vs-dense", res1), ("hw02-real-network-answering-and-training", res2), ("hw03-growth-many-small-nets-curvature", res3)):
    e = protocol.report(i, res, agent="hardware", notes="timings median over 10 random starts (hw01, hw03) or 5 trained networks (hw02) on a core shared with another agent; see swarm/agents/hardware/handoff.md")
    print(i, e["verdict"], json.dumps(e["judge"])[:600])
print("\nhw02 medians:")
raw = b2["raw"]
for k in ["t_masked_16tasks_s", "t_gather_16tasks_s", "t_comp_16tasks_s", "t_masked_incl_gate_s", "t_bmm_16tasks_s", "t_one_masked_all_rows_s", "train_full_s", "train_skip_s", "train_compact_s", "bmm_vs_loop_compacted", "one_masked_vs_loop_gather", "open_mean", "H"]:
    print(k, round(st.median(x[k] for x in raw), 6), [round(x[k], 5) for x in raw])
print("answer ratios vs masked", {k: [round(a, 2) for a in v["answer_time_ratio"]] for k, v in b2.items() if k != "raw" and "answer_time_ratio" in v})
print("bmm/gather", [round(a, 2) for a in b2["batched_all_tasks"]["all16_time_ratio"]])
print("\nhw03 medians:")
for k in ["grow_copy_400_s", "grow_spare_400_s", "grow_copy_4000_s", "grow_spare_4000_s", "loop16_s", "bat16_s", "adam_s", "curv_primal_s", "curv_dual_s", "jacobian_s"]:
    print(k, st.median(x[k] for x in b3["raw"]))
print({k: st.median(v) for k, v in b3["copy_each_time"].items()}, {k: st.median(v) for k, v in b3["curvature_step"].items()}, st.median(b3["loop_of_16"]["small_nets_time_ratio"]))
