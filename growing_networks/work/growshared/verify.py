"""verify.py SEEDS TAG [nested|ladder]  (growshared, round ten): the headline claims on random starts you choose; about 40 seconds for 5 seeds on one core
(nested: 10 seeds about 2 minutes, ladder: 10 seeds about 6 minutes). Uses the round-two settings (settings_r2.json: each arm tuned on seeds 600-607).
Writes only rows_verify_<TAG>_<family>.json in this folder (never the registered rows_final*.json). Claims (from gs008 and gs009):
 1 one grown shared network (all1) costs more than 1.8 x the separate networks run with the same learner (sep_g): median over your seeds
 2 shared groups with the reuse check (grp) cost between 0.8 and 1.15 x sep_g (median): sharing neither wins nor loses much
 3 the separate networks (sep_g) cost less than 0.7 x the separate networks of finding N4 (fresh_w) on the bracket tasks
 4 every arm learns every task on every seed
Use a different TAG each time; the same TAG resumes the same file."""
import sys, os, json
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import final, reports
import numpy as np
seeds = [int(s) for s in sys.argv[1].split(",")]; tag = sys.argv[2]; fam = sys.argv[3] if len(sys.argv) > 3 else "nested"
out = f"{H}/rows_verify_{tag}_{fam}.json"; assert "final" not in os.path.basename(out)
arms = ["fresh_w", "sep_g", "all1", "grp"]
rows = final.main(fam, seeds, out, arms, 2)
rows = {k: v for k, v in rows.items() if int(k) in seeds}
reports.table(rows, arms)
med = lambda v: float(np.median(v))
p = lambda a, b: [rows[s][a]["compute"] / rows[s][b]["compute"] for s in rows]
ok = lambda c: "HELD " if c else "WRONG"
print(ok(med(p("all1", "sep_g")) > 1.8), "1 all1 / sep_g median", round(med(p("all1", "sep_g")), 2))
g = med(p("grp", "sep_g")); print(ok(0.8 < g < 1.15), "2 grp / sep_g median", round(g, 2), f"(below 1 on {sum(x < 1 for x in p('grp', 'sep_g'))} of {len(rows)} seeds)")
if fam == "nested": print(ok(med(p("sep_g", "fresh_w")) < 0.7), "3 sep_g / fresh_w median", round(med(p("sep_g", "fresh_w")), 2))
print(ok(all(rows[s][a]["all_ok"] for s in rows for a in arms)), "4 every arm right on every seed")
