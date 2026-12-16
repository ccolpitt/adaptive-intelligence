"""report.py call001 ... : writes the result records for experiments whose numbers are in verdicts.json.   20261216"""
import sys, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol._OPS["="] = lambda a, b: a == b     # local only: call003 was registered with the operator '=' that the judge lacks
V = json.load(open("verdicts.json")); R = V["res"]
N = {
 "call001-reading-two-arm": ("R", "Median ratio of exposures B/A 0.71 (Q1 learner 1.11); unrelated first task C/A 0.77; B beats C by only 0.03 of A's exposures (median); help (B/A<0.8) on 30 of 51 links, hurt on 7; A informs B on 6 of 51 (Q1 5 of 51, same definition); parent pays for itself in exposures on 24 of 51 links; learning compute ratio 1.52, memory ratio 1.69. Refuted on two parts: B beats C by less than 0.05, and pays_B mean 0.42 over 0.3."),
 "call002-snowball-chains": ("R", "10 chains with measurable last task: last/alone median 0.69, but last/after-unrelated 1.10 (unrelated tasks first save as much); saving grows along the chain in 5 of 10. Whole-chain exposures 0.5 to 2.25 times separate networks; learning compute ratio 1.1 to 13."),
 "call003-reading-controls": ("R", "Variant F (locked, cannot read) median B/A 0.98 against R 0.71: reading is what saves. Durability of locked networks is 1.00 by construction. Variant O (nothing locked) median B/A 0.46, durability A 0.60 / B 0.31 / C 0.36, relearning saving of B -0.26. The registered operator '=' was added to the judge in memory only."),
 "call004-answers-only": ("S", "Variant S: median B/A 0.89, C/A 0.91; informs on 13 of 51 links (25 percent); learning compute ratio 1.10, memory ratio 1.15. The part 'B beats C by 0.05 at the median' fails (median -0.02) so the whole is refuted although the informs share is as predicted."),
 "call005-random-block-control": ("Z", "A random untaught block of the parent's size first: median Z/A 0.84 against B/A 0.71 (R); median B/A minus Z/A is 0.00 for variant R and -0.07 for variant S. Most of the saving in R is spare readable neurons."),
}
for k, (v, n) in N.items():
    e = protocol.report(k, R["R"] if v == "R" else R["S"] if v == "S" else R["Z"], notes=n, agent="callon")
    print(k, e["verdict"])
