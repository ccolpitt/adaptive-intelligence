import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
from report import ratio
res = {"arms": {"b0_chain8": {"ratio_s1": ratio("nested", 8, "b0", "s1")}, "b0_ops8": {"ratio_s1": ratio("ops", 8, "b0", "s1")},
                "fresh_ops8": {"ratio_s1": ratio("ops", 8, "fresh_w", "s1")}, "b0_mixed8": {"ratio_s1": ratio("mixed", 8, "b0", "s1")},
                "fresh_mixed8": {"ratio_s1": ratio("mixed", 8, "fresh_w", "s1")}}}
e = protocol.report("d006-choose-cheap-read-of-old-answers", res, agent="decide", notes="Ratios against S1 (same code, one hidden layer per task, tuned on seeds 100-103), paired by seed, seeds 200-209. chain8 = the eight chain tasks (sum mod 3 of the first 3..10 three-valued slots).")
print(e["verdict"], [p.get("verdict") for p in e["judge"]["parts"]])
