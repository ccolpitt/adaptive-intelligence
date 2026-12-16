import sys, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
R = json.load(open("verdicts3_results.json"))
e = protocol.report("call006-replicate-informs", {"arms": {"links": R["arms"]["links"]}}, agent="callon",
    notes="13 links picked after the first runs (selection); 40 fresh starts, variant S: median B/A 0.59, C/A 0.90, Z/A 0.90; B beat both C and Z by at least 0.1 on 9 of 13 links; 11 of 13 have the whole 95 percent interval of B/A below 0.9. Variant R: B/A 0.51, C/A 0.73, Z/A 0.90, 7 of 13.")
print(e["verdict"])
e = protocol.report("call007-chains-answers-only", {"arms": {"chains": R["arms"]["chains"]}}, agent="callon",
    notes="Variant S on 13 chains (10 with measurable last task): last/alone median 0.55 (supported); last/after-unrelated 1.18 (unrelated tasks first save as much or more on counting chains); largest whole-chain exposure ratio 1.83 (ball-world chain P1 -> two_steps -> three_steps) so the cap of 1.5 fails.")
print(e["verdict"])
