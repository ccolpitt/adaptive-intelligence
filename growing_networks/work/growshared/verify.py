"""verify.py SEEDS TAG [nested|ladder]  (growshared, round ten): the headline claims on random starts you choose, about 3 minutes for ten seeds on one core.
Writes only rows_verify_<TAG>_<family>.json in this folder (never the registered rows_final_*.json). Claims (from gs001, gs002, gs003, gs006):
 1 fixed-size shared network costs more than 1.8 x separate networks grown from small (fresh_w), median over your seeds
 2 one grown shared network (all1) costs more than the separate networks run with the same learner (sep_g) on EVERY seed
 3 shared groups with the reuse check (grp) cost less than sep_g on at least 7 of 10 seeds (nested only)
 4 every arm learns every task on every seed"""
import sys, os, json
sys.dont_write_bytecode = True
import final, reports
import numpy as np
seeds = [int(s) for s in sys.argv[1].split(",")]; tag = sys.argv[2]; fam = sys.argv[3] if len(sys.argv) > 3 else "nested"
H = os.path.dirname(os.path.abspath(__file__)); out = f"{H}/rows_verify_{tag}_{fam}.json"
assert "final" not in os.path.basename(out)
arms = ["fresh_w", "fixed", "sep_g", "all1", "grp"] if fam == "nested" else ["fresh_w", "sep_g", "all1", "grp"]
rows = final.main(fam, seeds, out, arms)
rows = {k: v for k, v in rows.items() if int(k) in seeds}
reports.table(rows, arms)
med = lambda v: float(np.median(v))
p = lambda a, b: [rows[s][a]["compute"] / rows[s][b]["compute"] for s in rows]
if fam == "nested": print(("HELD " if med(p("fixed", "fresh_w")) > 1.8 else "WRONG"), "1 fixed / fresh_w median", round(med(p("fixed", "fresh_w")), 2))
print(("HELD " if min(p("all1", "sep_g")) > 1.0 else "WRONG"), "2 all1 / sep_g min over seeds", round(min(p("all1", "sep_g")), 2))
below = sum(x < 1 for x in p("grp", "sep_g")); print(("HELD " if below >= 0.7 * len(rows) else "WRONG"), f"3 grp below sep_g on {below} of {len(rows)} seeds (median {med(p('grp', 'sep_g')):.2f}; against fresh_w {med(p('grp', 'fresh_w')):.2f})")
print(("HELD " if all(rows[s][a]["all_ok"] for s in rows for a in arms) else "WRONG"), "4 every arm right on every seed")
