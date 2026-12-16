"""Registers searchrules' round-thirteen experiments, once each. Usage: .venv/bin/python growing_networks/work/searchrules/register.py <id>"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from swarm import protocol
comp = protocol.component_versions(["network", "task ladder", "representation", "evaluator", "experiment protocol", "verdict calculator"])
D = "growing_networks/work/searchrules/"
SCORE = ("score S (lower is better) = 0.5*ln(compute/W0) + 0.5*ln(exposures/E0) + 3*(1 - share of phase-one questions still right after phase two) "
         "+ 1*(1 - share of phase-one tasks with every question right) + 5 per phase that does not end with every task right; W0 and E0 are the hand rule's medians on tuning seeds 13000-13024.")
REC = {
 "sr001-evolutionary-search": dict(
    question="Does a mutate-and-keep-the-best search over the learner's rules (task choice, tests, rehearsal, growth, step size) find a rule that scores better than today's best hand-written rule on the tuning seeds, and does it do so by more than the noise between seeds?",
    hypothesis="Finding Q2 and the durable handoff showed that a few of the hand-set numbers (test period, stall window, neurons per addition, step size, rehearsal) move cost and slips by 10 to 40 percent, and that they interact (rehearsal costs compute but saves relearning). A hand rule sets them one at a time. A search over all of them together should find a combination at least 0.2 score units better than the hand rule (0.2 is about 20 percent less compute or exposures at equal durability). Finding F1 to F3 warns that a blind search finds whatever its score rewards, so the score includes durability and a penalty for any task not learned, and the final test is on seeds the search never saw (sr002). Not tuned first: I only ran the hand rule and round eleven's rule on two seeds each to check the code works.",
    prediction={"all": [{"measure": "gain_ladder", "arm": "paired", "is": ">", "value": 0.2}, {"measure": "gain_bank", "arm": "paired", "is": ">", "value": 0.2}]},
    arms={"paired": "per tuning seed, the hand rule's score minus the best found rule's score (positive = found rule better), on the ladder (8 then 8 tasks) and on the bank (24 tasks, order C, 12 then 12); " + SCORE},
    tasks=["ladder 8|8", "bank order C 24 tasks 12|12"], components=comp, representation="binary (3 nodes per number, +1/-1 digits)", seeds=list(range(13000, 13050)),
    budget={"core": 0, "search_seconds": 3300, "cap_steps_per_phase": 4000},
    command="bash growing_networks/work/searchrules/pin.sh growing_networks/work/searchrules/search.py 3300  (from that folder)",
    notes="The search runs on 4 rotating tuning seeds per generation, 12 children and 4 parents per generation. The registered numbers come from re-running the final best rule and the hand rule on all 50 tuning seeds (in-sample; the real test is sr002)."),
 "sr002-test-found-rules": dict(
    question="Do the best three rules found by the search of sr001 score better than today's best hand-written rule on 20 random starts the search never saw (seeds 13050 to 13069), on the ladder and on 24 tasks of the task bank in order C?",
    hypothesis="The search used 4 seeds per generation out of 13000 to 13049 and reached a lower running score than the hand rule, but the seeds repeated about three times and the search keeps the luckiest candidates, so some of the gain is selection on noise (the winner's curse). I expect most of it to be real, because the three best rules agree on many genes (task choice 40 percent random, rehearsal every 25 steps, neurons added = twice the open tasks, stall window 10, step size 0.05, test period adapting between 3 and 25) and agreement of independent mutation paths is hard to get from noise. I expect the best found rule's median score to be lower than the hand rule's by at least 0.15 on each task set, and the compute and exposures of the found rule not to be above the hand rule's by more than 10 percent. I have seen the search's own running scores (about 0.4 for found rules against 0.9 to 1.0 for the hand rule in generation 0) but not any result on seeds 13050 to 13069.",
    prediction={"all": [{"measure": "gain_ladder", "arm": "found1_minus_hand", "is": ">", "value": 0.15}, {"measure": "gain_bank", "arm": "found1_minus_hand", "is": ">", "value": 0.15},
                        {"measure": "work_ratio", "arm": "found1_over_hand", "is": "<", "value": 1.1}, {"measure": "expo_ratio", "arm": "found1_over_hand", "is": "<", "value": 1.1}]},
    arms={"found1_minus_hand": "per seed and set, hand score minus found rule 1's score (positive = found better)", "found1_over_hand": "per seed, found rule 1's compute (or exposures) over the hand rule's, median over both task sets pooled; " + SCORE},
    tasks=["ladder 8|8", "bank order C 24 tasks 12|12"], representation="binary (3 nodes per number, +1/-1 digits)", seeds=list(range(13050, 13070)),
    budget={"core": 0, "cap_steps_per_phase": 8000},
    command="bash growing_networks/work/searchrules/pin.sh growing_networks/work/searchrules/test.py growing_networks/work/searchrules/test_rows.json 13050-13069 found1,found2,found3,hand,round11  (from that folder; genomes in found.json)",
    notes="Genomes are in growing_networks/work/searchrules/found.json (found1 to found3 are the three best running means of the search) and sr.HAND, sr.ROUND11."),
 "sr003-memory-priced-search": dict(
    question="If the score also charges for the neurons the network ends with (a stand-in for the memory ratio, which the owner ranks second), does a second search still find a rule that beats the hand rule, and does it end with fewer neurons than the first search's best rule?",
    hypothesis="The first search's best rules all end at the 160-neuron cap (the hand rule ends at 61 to 92). Finding Q7 found that spare room in grown networks gave as much forward help as true knowledge, and durability here may also come from spare room, which costs memory and answering compute that the score of sr001 did not charge. Adding 0.5*ln(neurons at the end / 80) to the score makes a larger network pay. I expect a second search (same moves, different random starts, 20 minutes) to end with a best rule whose median final neuron count is under 0.8 times found rule 1's, while its exposures stay under 0.8 times the hand rule's. I have seen sr002's results (found rule 1: 0.48 times the hand rule's exposures, 1.24 times its compute, 165 neurons).",
    prediction={"all": [{"measure": "H_ratio", "arm": "mem1_over_found1", "is": "<", "value": 0.8}, {"measure": "expo_ratio", "arm": "mem1_over_hand", "is": "<", "value": 0.8}]},
    arms={"mem1_over_found1": "per seed and set, neurons at the end of the memory-priced best rule over found rule 1's", "mem1_over_hand": "per seed and set, exposures of the memory-priced best rule over the hand rule's"},
    tasks=["ladder 8|8", "bank order C 24 tasks 12|12"], representation="binary (3 nodes per number, +1/-1 digits)", seeds=list(range(13070, 13100)),
    budget={"core": 0, "search_seconds": 1200, "cap_steps_per_phase": 4000},
    command="MEM=1 bash growing_networks/work/searchrules/pin.sh growing_networks/work/searchrules/search.py 1200  (from that folder), then final.py",
    notes="Search on tuning seeds 13000-13049; evaluated on 13070-13099 together with sr004."),
 "sr004-spare-room-hypothesis": dict(
    question="Does found rule 1's advantage over the hand rule come mostly from spare room (it grows to the 160-neuron cap) and not from its other settings?",
    hypothesis="From the reading of the found rules: all three end at 160 neurons, and finding Q7 says spare room in grown networks gave as much forward help as true knowledge. If spare room explains the gain, then capping found rule 1 at 90 neurons (about the hand rule's size on the bank) keeps less than half of its score gain over the hand rule on each task set. If instead the other settings (40 percent random task choice, rehearsal every 25 steps, test period adapting between 3 and 25, step size 0.05) carry the gain, the capped rule keeps more than half. I expect less than half on both task sets, with low confidence (the ladder's hand rule ends at 61, so a cap of 90 leaves room there). Not tuned: this is the first time the cap is varied.",
    prediction={"all": [{"measure": "capped_gain_minus_half_ladder", "arm": "cap90", "is": "<", "value": 0.0}, {"measure": "capped_gain_minus_half_bank", "arm": "cap90", "is": "<", "value": 0.0}]},
    arms={"cap90": "per seed, (hand score minus capped found rule 1's score) minus half of (hand score minus uncapped found rule 1's score); negative means the capped rule kept less than half of the gain"},
    tasks=["ladder 8|8", "bank order C 24 tasks 12|12"], representation="binary (3 nodes per number, +1/-1 digits)", seeds=list(range(13070, 13100)),
    budget={"core": 0, "cap_steps_per_phase": 8000},
    command="bash growing_networks/work/searchrules/pin.sh growing_networks/work/searchrules/test.py growing_networks/work/searchrules/final_rows.json 13070-13099 found1,found1cap90,hand,mem1",
    notes="found1cap90 is found rule 1 with hmax=90 (the learner's own neuron cap)."),
}
i = sys.argv[1]
protocol.register(dict(dict(components=comp), id=i, agent="searchrules", script=D + "sr.py", **{k: v for k, v in REC[i].items() if k != "components"}))
print("registered", i)
