"""Registers the callon experiments (round thirteen, 20261216) BEFORE the registered runs. usage: register.py call001 [call002 call003]
Honest note: call.py was written and smoke-tested on four links (seed 13290), and one design number (init_old, the starting size of the weights on
old features: 0.0, 0.3 or 1.0) was chosen on calibration seeds 13290-13292 over 11 links (tune.py, 0.3 chosen: B beat the unrelated first task on most starts).
That tuning showed median ratio of exposures after parent / alone about 0.55 and after an unrelated task / alone about 0.8 on those 11 links, which were
picked as links where stepping had seen a saving, so they overstate the full bank. A smoke chain run (seed 13290, chains.py) showed that the reading
learner costs much more than alone on P1->two_steps and B1->right3. No result on seeds 13200-13299 had been seen when these predictions were written."""
import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
SEEDS = list(range(13200, 13212))
C = dict(agent="callon", representation="bank 'ordered' input code, left-aligned, zero-padded per link; one block of tanh neurons per task that reads the inputs and every feature (hidden outputs and answer outputs) of the earlier blocks; one answer head per task; earlier blocks locked once learned (variant R)",
         components={}, budget={"max_steps_child": 4000, "max_steps_later_task": 1500, "core": "2"}, seeds=SEEDS,
         source="swarm/ROUND13.md; swarm/agents/callon/brief.md; findings B1, B2, B6, M6, Q1, Q3, Q8; wiki/Formal definitions.md section 2a",
         notes=("Exposure = one showing of one question; one step shows every training question once. Arms as in finding Q1: A child from nothing; B parent then child; C an unrelated task "
                "(stepping's choice) then child; chain = whole chain then child. Child taught on two thirds of its questions. Variant R reads and freezes; F cannot read (fresh and protected); O reads and nothing is frozen."))
CMD = "cd growing_networks/work/callon && OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore run.py rows_R.jsonl 13200-13211 R ; python analyse.py"
which = sys.argv[1:]
if "call001" in which:
    protocol.register(dict(C, id="call001-reading-two-arm", tasks=["the 70 links of the task bank used in finding Q1 (growing_networks/work/stepping/links.py)"],
        question="If a later task's neurons can read the neurons and answers of earlier tasks (earlier blocks locked), does the simpler task first cut the exposures of the complex task on most measurable links, against an unrelated first task, and does the parent pay for itself?",
        hypothesis=("Reading removes the wall named in finding Q1 (the child no longer retrains the parent's neurons), so the saving should reach well beyond the one link in five of Q1. But finding Q7 and the smoke runs show that "
                    "spare frozen neurons help a little whatever they were taught, and many extra input connections slow the child where the parent is not related, so the specific gain over the unrelated first task should be smaller than the gain over nothing, and the parent's own cost should seldom be repaid."),
        prediction={"all": [
            {"measure": "ratio_B_over_A", "arm": "links", "is": "<", "value": 0.9, "stat": "median"},
            {"measure": "ratio_B_minus_C", "arm": "links", "is": "<", "value": -0.05, "stat": "median"},
            {"measure": "helped_B", "arm": "links", "is": ">=", "value": 0.4, "stat": "mean"},
            {"measure": "hurt_B", "arm": "links", "is": "<", "value": 0.15, "stat": "mean"},
            {"measure": "pays_B", "arm": "links", "is": "<", "value": 0.3, "stat": "mean"}]},
        arms={"A": "child from nothing", "B": "parent first", "C": "unrelated task first", "chain": "whole chain first"},
        command=CMD, script="growing_networks/work/callon/call.py"))
if "call002" in which:
    protocol.register(dict(C, id="call002-snowball-chains", tasks=["13 chains of 3 to 7 tasks, see chains.py"],
        question="Along a chain of three to seven tasks taught in order on one reading network, does the saving for each later task (exposures given the earlier tasks, over exposures alone) grow with the position in the chain, and does it beat the same count of unrelated tasks first?",
        hypothesis="Where each task is the previous one with more items (counting chains), the last tasks can read many earlier answers, so the saving should grow along the chain; where each task needs a new calculation (the ball-world and bracket chains) reading adds noise and the saving should not grow. Median over all chains: last position cheaper than alone, and cheaper than after unrelated tasks.",
        prediction={"all": [
            {"measure": "ratio_last_over_alone", "arm": "chains", "is": "<", "value": 0.8, "stat": "median"},
            {"measure": "ratio_last_over_unrelated", "arm": "chains", "is": "<", "value": 1.0, "stat": "median"},
            {"measure": "saving_grows", "arm": "chains", "is": ">=", "value": 0.5, "stat": "mean"}]},
        arms={"alone": "each task alone", "R": "chain on a reading network", "F": "chain on a network that cannot read", "ctrl": "unrelated tasks first"},
        command="OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore chains.py rows_chains.jsonl 13200-13211 ; python analyse.py", script="growing_networks/work/callon/chains.py"))
if "call003" in which:
    protocol.register(dict(C, id="call003-reading-controls", tasks=["the 70 links of the task bank"],
        question="Is the saving in call001 due to reading (variant F, same locked blocks but no reading, against variant R), and what happens to durability and to the saving when nothing is locked (variant O)?",
        hypothesis=("Variant F should save less than R on the links where R helped, because the saving there comes from reading the parent's answer or neurons (finding B1). "
                    "With nothing locked (O), the child's durability gain from the parent stays under 0.1 (finding Q1: three later tasks overwrite whatever shared neurons hold), while with locking durability is exactly 1.0 by construction."),
        prediction={"all": [
            {"measure": "ratio_F_minus_R", "arm": "links", "is": ">", "value": 0.05, "stat": "median"},
            {"measure": "durability_R", "arm": "links", "is": "=", "value": 1.0, "stat": "median"},
            {"measure": "durability_gain_O", "arm": "links", "is": "<", "value": 0.1, "stat": "median"}]},
        arms={"R": "read and locked", "F": "locked, cannot read", "O": "read, nothing locked"},
        command="OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore run.py rows_F.jsonl 13200-13211 F ; run.py rows_O.jsonl 13200-13211 O ; python analyse.py", script="growing_networks/work/callon/call.py"))
if "call004" in which:
    protocol.register(dict(C, id="call004-answers-only", tasks=["the 70 links of the task bank"],
        question="If a new task may read only the ANSWER outputs of earlier tasks (not their hidden neurons), is the help of an unrelated first task smaller and the specific help of the parent larger, so that more links show 'A informs B'?",
        hypothesis=("Written after seeing call001's variant R result (median ratio of exposures after the parent / alone 0.71, after an unrelated task / alone 0.77, informs on 6 of 51 links): "
                    "most of the help of variant R is generic, from many spare locked neurons the new task can read whatever they were taught. Reading only earlier answers gives far fewer spare features, "
                    "so an unrelated first task should help much less (median C/A above 0.85) while a parent whose answer is a step in the child's answer should still help, so the parent should beat the unrelated task on a larger share of links (A informs B on at least 20 percent of measurable links)."),
        prediction={"all": [
            {"measure": "ratio_C_over_A", "arm": "links", "is": ">", "value": 0.85, "stat": "median"},
            {"measure": "ratio_B_minus_C", "arm": "links", "is": "<", "value": -0.05, "stat": "median"},
            {"measure": "informs", "arm": "links", "is": ">=", "value": 0.2, "stat": "mean"}]},
        arms={"A": "child from nothing", "B": "parent first", "C": "unrelated task first", "chain": "whole chain first"},
        command="OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore run.py rows_S.jsonl 13200-13211 S", script="growing_networks/work/callon/call.py",
        notes=C["notes"] + " Variant S: the new block reads x and the earlier tasks' answer features only; earlier blocks locked."))
if "call005" in which:
    protocol.register(dict(C, id="call005-random-block-control", tasks=["the 70 links of the task bank"],
        question="How much of the saving of the reading learner (variant R) is just the presence of spare locked neurons that the new task can read? Control: a block of untrained random neurons of exactly the size of the parent's block, then the child.",
        hypothesis=("Written after call001 (median ratio of exposures with an unrelated first task / alone 0.77 against 0.71 with the parent) and the smoke chains (unrelated tasks first saved as much as the chain on counting chains). "
                    "If spare readable neurons alone explain the help, then a random untaught block gives a median ratio Z/A below 0.85 and the parent's specific saving over it, B/A minus Z/A, is a median of less than 0.15 (the parent's true help over mere spare room is small)."),
        prediction={"all": [
            {"measure": "ratio_Z_over_A", "arm": "links", "is": "<", "value": 0.85, "stat": "median"},
            {"measure": "ratio_B_minus_Z", "arm": "links", "is": ">", "value": -0.15, "stat": "median"}]},
        arms={"A": "child from nothing", "B": "parent first", "Z": "random untaught block of the parent's size first"},
        command="OMP_NUM_THREADS=1 taskset -c 2 ../../../.venv/bin/python -W ignore runz.py rows_Z.jsonl 13200-13211 R rows_R.jsonl", script="growing_networks/work/callon/call.py",
        notes=C["notes"] + " Arm Z: random frozen block, no training, same size as the parent's block in arm B on the same start."))
CH_REP = "n_equal,parity4,parity6,abs_diff,any_row_full,has_line,count6,lit_diff,faster_clip"
if "call006" in which:
    protocol.register(dict(C, id="call006-replicate-informs", seeds=list(range(13220, 13260)), tasks=["every link whose child is one of: " + CH_REP],
        question="On 40 fresh random starts, do the links where the parent beat both the unrelated first task and the random untaught block in call001 and call004 (variants R and S) still show a saving over all three?",
        hypothesis=("These children were picked after seeing call001 and call004 (selection), so the first-run figures are inflated. If the help of the parent is real and specific, on new starts the median ratio of exposures B/A over these links stays below 0.85, "
                    "and B stays below both the unrelated-task arm and the random-block arm by a median of at least 0.1 of the child's exposures alone, for variant S."),
        prediction={"all": [
            {"measure": "ratio_B_over_A", "arm": "links", "is": "<", "value": 0.85, "stat": "median"},
            {"measure": "ratio_B_minus_C", "arm": "links", "is": "<", "value": -0.1, "stat": "median"},
            {"measure": "ratio_B_minus_Z", "arm": "links", "is": "<", "value": -0.1, "stat": "median"}]},
        arms={"A": "child from nothing", "B": "parent first", "C": "unrelated task first", "Z": "random untaught block first"},
        command="run.py rows_Srep.jsonl 13220-13259 S " + CH_REP + " ; runz.py rows_ZSrep.jsonl 13220-13259 S rows_Srep.jsonl " + CH_REP, script="growing_networks/work/callon/call.py",
        notes=C["notes"] + " Selected after seeing the first runs (selection effect); fresh starts 13220-13259. Same runs repeated for variant R."))
if "call007" in which:
    protocol.register(dict(C, id="call007-chains-answers-only", tasks=["13 chains of 3 to 7 tasks, see chains.py"],
        question="On chains of three to seven tasks, does reading only earlier answers (variant S) give a saving that grows along the chain, and is it above the saving after the same number of unrelated tasks (the control that beat the reading learner on counting chains in call002)?",
        hypothesis=("Written after call002, in which unrelated tasks first saved as much as or more than the chain on counting chains (spare locked neurons help whatever they were taught) and reading everything cost 2 to 5 times too many exposures on the ball-world and bracket chains. "
                    "With answers only there are far fewer spare features and far fewer inputs to ignore, so the last task of the chain should need fewer exposures than alone (median ratio below 0.9) and no more than after unrelated tasks (median ratio at most 1.0), and no chain should cost more than 1.5 times its separate networks in exposures."),
        prediction={"all": [
            {"measure": "ratio_last_over_alone", "arm": "chains", "is": "<", "value": 0.9, "stat": "median"},
            {"measure": "ratio_last_over_unrelated", "arm": "chains", "is": "<=", "value": 1.0, "stat": "median"},
            {"measure": "whole_chain_ratio", "arm": "chains", "is": "<", "value": 1.5, "stat": "max"}]},
        arms={"alone": "each task alone", "S": "chain, answers only", "ctrlS": "unrelated tasks first, answers only"},
        command="chains.py rows_chainsS.jsonl 13200-13211 alone,S,ctrlS", script="growing_networks/work/callon/chains.py"))
