"""register.py <which>: writes the experiment records of agent embeddings (round thirteen) BEFORE the runs they describe."""
import sys
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
CUR = ("copy not and or same different and3 or3 and4 or4 none3 count2 count3 majority3 exactly_two3 count4 n_plus_one plus_two plus_three minus_one minus_two "
       "n_equal n_less n_max n_compare n_add n_sub abs_diff n_mul diff_at_least_2 within_one add3 sub3 addsub mul_add max3 rank_of_first").split()
REP = ("task bank tasks; one network EmbNet (growing_networks/work/embeddings/emb.py): a learned vector for every input symbol (true/false, on/off, whole numbers), "
       "a learned vector for every word of the written instruction (the instruction vector is their mean), one hidden layer of tanh neurons reading the slot vectors and the "
       "instruction vector, one answer neuron per answer symbol (untied) or answer vectors tied to the input symbol vectors (tied)")
TUNE = (" Tuning disclosure: before registering, the program was run on tuning seeds 13390 and 13391 only (never reported as results) with 12 settings tried "
        "(neuron cap 128 or 256, neurons added per stall 2 or 4, rehearsed old tasks 2 or 4, learning rate 0.03 or 0.1, first-layer size 8 or 32); the settings used are "
        "neurons added per stall 4, cap 256, 4 rehearsed old tasks, learning rate 0.03. The pilot on seed 13390 (all 8 arms, cap 128) showed the shared network needing "
        "about twice the showings of separate networks, so prediction emb005 was written after seeing that pilot. Experiment seeds are 13300 to 13389.")
C = dict(agent="embeddings", representation=REP, components=protocol.component_versions(), script="growing_networks/work/embeddings/run_main.py")
w = sys.argv[1]
if w == "emb001":
    protocol.register(dict(C, id="emb001-measures-known-cases", seeds=list(range(13300, 13400)), tasks=["none (constructed vectors, no learning)"],
        script="growing_networks/work/embeddings/measures_check.py", follows=[],
        question="Do the two measures of an embedding space (ORDER SCORE: rank correlation between the gap in value of two whole numbers and the distance between their vectors; PAIR PERCENTILE: the share of all pairs of vectors that are LESS alike, by cosine, than a named pair) score constructed cases as they should, and how much do they vary on random vectors?",
        hypothesis="A measure is only worth using if it gives about 1 for a space built to be in order, about 0 for random vectors, and if a pair built to be a copy scores near 1 and a random pair near 0.5. Noise on random vectors sets the smallest score worth believing." + " Registered after the first run of the script (a check with no learning, run once to see it work; the thermometer case was then corrected from 8 to 18 thresholds because the first version saturated for values above 1, which was the test's fault, not the measure's).",
        prediction={"all": [{"measure": "order", "arm": "thermometer", "is": ">", "value": 0.95, "stat": "min"}, {"measure": "order", "arm": "random", "is": "<", "value": 0.3, "stat": "mean"},
                            {"measure": "pair", "arm": "copies", "is": ">", "value": 0.95, "stat": "min"}, {"measure": "pair", "arm": "random_pair", "is": "<", "value": 0.6, "stat": "mean"}]},
        arms={"thermometer": "vectors of the whole numbers built as thermometer codes (in order by construction)", "thermometer_noisy": "same plus noise of size 0.5", "random": "random vectors",
              "copies": "'on' made an exact copy of 'true'", "random_pair": "'true' and 'on' random"}, budget="no learning", command="growing_networks/work/embeddings/measures_check.py"))
SEEDS = list(range(13300, 13310))
ARMS = {"base": "untied answers, vectors of 8 numbers, learned", "d2": "same with vectors of only 2 numbers, never grown", "grow_d": "vectors start at 2 numbers; on every second stall one more number is added to every vector (up to 8)",
        "tied": "base, but the vector of an answer value is the vector of the input symbol of the same value (shared between input and output)", "grow_tied": "grow_d and tied",
        "frozen": "base, but the vectors stay at their random starting values (control: are learned vectors needed?)", "decay": "base plus a cost 0.01 x mean square of the vectors (pulls all vectors towards zero)",
        "pull": "OUTSIDE HAND, declared: base plus a cost 0.1 x squared distance between the vectors of neighbouring whole numbers (what would remove it: arm tied and a task set where order is needed)",
        "sep": "one separate network per task, same learning rule, no instruction, only its own symbols and answer neurons"}
if w == "main":
    common = dict(seeds=SEEDS, tasks=CUR, budget="1500 steps per task, at most 256 neurons, vectors of at most 8 numbers",
                  command="growing_networks/work/embeddings/run_main.sh all 13300-13309")
    protocol.register(dict(C, id="emb002-space-forms", **common, arms=ARMS,
        question="Taught 37 task-bank tasks simple-first in one network with learned vectors, do the vectors of whole numbers come out in order of value, and do vectors of different symbols with the same meaning (true and on, false and off) come out alike?",
        hypothesis="Finding K2 (round six): where a task needs order (less, add) the learned vectors of the digits line up in value order; where it needs only sameness they do not. This curriculum has many tasks that need order (comparing, adding, subtracting, counting on), so the input vectors of 0 to 7 should show an order score above 0.4 in the base arm (random vectors score 0.0 +- 0.19, finding of emb001). 'true' and 'on' are different symbols that stand in the same role (a bit of input) in different skills; the network was never told so. If the shared hidden neurons are reused across the two skills their vectors should end alike (pair percentile above 0.75 against about 0.5 for a random pair and for the mismatched pair true and off)." + TUNE,
        prediction={"all": [{"measure": "order_in", "arm": "base", "is": ">", "value": 0.4}, {"measure": "pct", "arm": "true_on_base", "is": ">", "value": 0.75},
                            {"measure": "pct", "arm": "true_on_base", "is": ">", "than_arm": "true_off_base", "times": 1.0}, {"measure": "all_ok", "arm": "base", "is": ">=", "value": 1.0}]}))
    protocol.register(dict(C, id="emb004-rules-that-shape-the-space", **common, arms=ARMS, follows=["emb002-space-forms"],
        question="Do rules that change how the space forms (growing the length of the vectors, sharing vectors between input and output, a cost pulling vectors to zero, a declared outside-hand pull between neighbouring numbers) change the showings needed to learn tasks, or the held-back accuracy?",
        hypothesis="Sharing the vector of an answer value with the input symbol of the same value (arm tied) lets the answer side learn order from the input side, so the order score of the input vectors rises by more than 0.2 over the base arm, and held-back accuracy above the commonest-answer share rises. Growing the length of the vectors from 2 to 8 needs fewer showings than staying at 2 (room that is added only when learning stalls). Learned vectors need fewer showings than frozen random ones. The pilot on tuning seed 13390 had tied needing MORE showings than base (158,765 against 118,145), so I do not predict fewer showings for tied." + TUNE,
        prediction={"all": [{"measure": "order_in", "arm": "tied", "is": ">", "than_arm": "base", "times": 1.0}, {"measure": "held_above_maj", "arm": "tied", "is": ">", "than_arm": "base", "times": 1.0},
                            {"measure": "expo_new", "arm": "grow_d", "is": "<", "than_arm": "d2", "times": 1.0}, {"measure": "expo_new", "arm": "base", "is": "<", "than_arm": "frozen", "times": 1.0}]}))
    protocol.register(dict(C, id="emb005-shared-vs-separate", **common, arms=ARMS, follows=["emb002-space-forms"],
        question="What are the learning compute ratio (multiply-adds of training, by formula), the memory ratio (numbers kept) and the exposure ratio (showings of the new task's questions) of the one network against 37 separate networks given the same learning rule?",
        hypothesis="Finding Q3 (round twelve): one program cost 1.4 to 2.5 times separate networks. Here the instruction only adds to each neuron's input (no switches), so every neuron is disturbed by every task, and the network needs old tasks practised; so the shared network needs more than 1.5 times the showings and more than 1.5 times the learning compute of the separate networks, and keeps fewer numbers than the separate networks (memory ratio below 1: the separate networks each carry their own vectors and answer neurons). Written after seeing the tuning-seed pilot, in which the shared network needed 2.2 times the showings." + TUNE,
        prediction={"all": [{"measure": "expo_new", "arm": "base", "is": ">", "than_arm": "sep", "times": 1.5}, {"measure": "ledger", "arm": "base", "is": ">", "than_arm": "sep", "times": 1.5},
                            {"measure": "params", "arm": "base", "is": "<", "than_arm": "sep", "times": 1.0}]}))
print("registered", w)
if w == "informs":
    protocol.register(dict(C, id="emb003-space-predicts-informs", seeds=list(range(13310, 13320)), tasks=["20 tasks of the curriculum, all ordered pairs; see informs.py"],
        script="growing_networks/work/embeddings/informs.py", command="growing_networks/work/embeddings/run_informs.sh 13310-13319", budget="1500 steps per task, at most 256 neurons",
        question="For ordered pairs of tasks (A, B), does how alike the instruction vectors of A and B are (cosine, measured in the network that has just learned A) predict how much learning A first cuts the showings needed to learn B, beside the same measure for an unrelated-task control, and does it predict better than the plain overlap of the words of the two instructions?",
        hypothesis="Forward help (conviction 2) is measured as showings to learn B from nothing minus showings to learn B after A, minus the mean of the same for the unrelated tasks (not built on, not building on, other skill), so spare room cannot pass as knowledge (finding Q7). If the space is a world model, closeness of instruction vectors should predict excess help (rank correlation above 0.15). But the instruction vector is a mean of word vectors, so most of its structure is the words themselves; I expect plain word overlap to correlate with the help at least as well as the cosine does (cosine's rank correlation below word overlap's)." + TUNE,
        prediction={"all": [{"measure": "rho_excess_help", "arm": "cosine", "is": ">", "value": 0.15}, {"measure": "rho_excess_help", "arm": "cosine", "is": "<", "than_arm": "word_overlap", "times": 1.0}]},
        arms={"cosine": "cosine of the two instruction vectors after A", "word_overlap": "share of words (of the larger set) that the two instructions have in common (no network)",
              "shared_symbols": "share of the input and answer symbols the two tasks have in common (no network)", "builds_on": "1 if the task bank says B builds on A, else 0"}))
if w == "replicate":
    TUNE2 = " Seeds 13320 to 13339 were not used in any earlier run; settings are those of emb002 and emb003, unchanged, written after seeing their results (emb002/004/005 on 13300-13309: tied had higher held-back accuracy than base on 10 of 10 starts; emb003 on 13310-13319: cosine correlated NEGATIVELY with excess help)."
    protocol.register(dict(C, id="emb006-replicate-main", seeds=list(range(13320, 13340)), tasks=CUR, follows=["emb004-rules-that-shape-the-space", "emb005-shared-vs-separate"],
        budget="1500 steps per task, at most 256 neurons", command="growing_networks/work/embeddings/run_main2.sh base,tied,pull,frozen,sep 13320-13339",
        question="On 20 new random starts, do the three main results of the first 10 hold: (1) sharing the answer vector with the input vector (tied) raises held-back accuracy above the commonest-answer share; (2) learned vectors reach order of value (order score) where frozen random vectors do not; (3) the shared network needs about twice the showings of separate networks?",
        hypothesis="The first 10 starts gave: held-back accuracy above the commonest-answer share 0.137 (tied) against 0.071 (base), higher on 10 of 10 starts; order score 0.55 (base) against -0.02 (frozen); exposure ratio 2.1. If these are real they repeat on 20 new starts. I expect all three to repeat." + TUNE2,
        prediction={"all": [{"measure": "held_above_maj", "arm": "tied", "is": ">", "than_arm": "base", "times": 1.0}, {"measure": "order_in", "arm": "base", "is": ">", "than_arm": "frozen", "times": 1.0},
                            {"measure": "order_in", "arm": "base", "is": ">", "value": 0.3}, {"measure": "expo_new", "arm": "base", "is": ">", "than_arm": "sep", "times": 1.5}]},
        arms={k: ARMS[k] for k in ["base", "tied", "pull", "frozen", "sep"]}))
    protocol.register(dict(C, id="emb007-replicate-informs", seeds=list(range(13340, 13360)), tasks=["20 tasks, all ordered pairs; see informs.py"], script="growing_networks/work/embeddings/informs.py",
        budget="1500 steps per task, at most 256 neurons", command="growing_networks/work/embeddings/run_informs.sh 13340-13359 (rows_informs2.json)", follows=["emb003-space-predicts-informs"],
        question="On 20 new random starts, is the rank correlation between instruction-vector cosine and excess help again below zero, and again below that of plain word overlap's AUC for telling 'builds on' pairs?",
        hypothesis="emb003 gave cosine rho -0.13 (every start between -0.25 and 0.00): the more alike two instructions looked, the LESS learning one helped the other, because tasks that share symbols with different answers (equal, less) disturb each other. I expect the sign to repeat." + TUNE2,
        prediction={"measure": "rho_excess_help", "arm": "cosine", "is": "<", "value": 0.0}, arms={"cosine": "as emb003", "word_overlap": "as emb003"}))
print("registered", w)
if w == "need":
    protocol.register(dict(C, id="emb008-order-needs-order-tasks", seeds=list(range(13360, 13380)), tasks=["n_equal", "n_less", "n_max", "n_compare"], script="growing_networks/work/embeddings/need.py",
        budget="1500 steps per task, at most 256 neurons", command="growing_networks/work/embeddings/run_need.sh 13360-13379",
        question="Do the vectors of the whole numbers 0 to 7 come out in order of value only when the tasks taught need order (finding K2), and not when the only task taught asks whether two numbers are the same?",
        hypothesis="Finding K2: vectors line up in order where the task needs order (less, add) and not where it needs only sameness (equal). Untaught vectors (arm none) stay random, order score 0.0 +- 0.19. Teaching only 'are the two numbers the same' should leave the order score below 0.2 (the median), teaching 'is the first smaller' or three order tasks should lift it above 0.4. Seeds not used before; the small curricula were not piloted.",
        prediction={"all": [{"measure": "order_in", "arm": "equal_only", "is": "<", "value": 0.2}, {"measure": "order_in", "arm": "less_only", "is": ">", "value": 0.4}, {"measure": "order_in", "arm": "order_three", "is": ">", "value": 0.4}]},
        arms={"equal_only": "teach only n_equal", "less_only": "teach only n_less", "equal_then_less": "n_equal then n_less", "order_three": "n_less, n_max, n_compare", "none": "nothing taught (random vectors)"}))
    print("registered need")
