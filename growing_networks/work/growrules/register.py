import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol

W = "growing_networks/work/growrules/"
ENV = "OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 1 .venv/bin/python -W ignore "
COMMON = ("Pilot runs before registering (seeds 1 to 3, not used in the registered runs): grow-then-remove on the calculator, bracket task 1 and bracket task 2 with product neurons "
          "ended at 4, 3 and 8 or 9 hidden neurons, which is how the code was checked against findings K5 and L2; a pull toward zero of 0.0004 per step during growth blocked fitting on sums, "
          "so the registered pull is 0.0001 (and a version applied only after the first fit). ")

protocol.register(dict(
 id="gr01-smallest-on-larger-tasks", agent="growrules",
 question="On tasks that need several hidden neurons (the calculator, bracket tasks 1 and 2), does 'add a neuron when learning stalls, then remove what is not needed' end at the smallest known fixed-size network, with adding neurons and with product neurons?",
 hypothesis="Finding O2 showed the policy reaching the proven smallest network on small true-or-false tasks that need at most one hidden neuron. Findings J5, K5 and L2 give the smallest known fixed sizes under Adam and cross-entropy: calculator 8 adding or 4 product; bracket task 1 6 adding or 3 product; bracket task 2 16 adding or 8 product (two layers). With a new neuron lined up with the remaining error, one neuron added at a time, and a removal kept only if the network is right after a little retraining, I expect the grown-then-removed network to be at or below those sizes for product neurons on all three tasks, and for adding neurons on bracket task 1. I do not expect the adding network to learn the calculator within 8,000 steps (pilot: 0 of 2 at 6,000).",
 prediction={"all":[
   {"measure":"learned","arm":"calc_p","is":">=","value":1},{"measure":"learned","arm":"B1_p","is":">=","value":1},{"measure":"learned","arm":"B2_p","is":">=","value":1},{"measure":"learned","arm":"B1_a","is":">=","value":1},
   {"measure":"hidden_end","arm":"calc_p","is":"<=","value":4},{"measure":"hidden_end","arm":"B1_p","is":"<=","value":3},{"measure":"hidden_end","arm":"B2_p","is":"<=","value":8},{"measure":"hidden_end","arm":"B1_a","is":"<=","value":6},
   {"measure":"learned","arm":"calc_a","is":"<","value":1},
   {"measure":"learned","arm":"fixed_known_calc_p","is":">=","value":1},{"measure":"learned","arm":"fixed_known_B1_p","is":">=","value":1},{"measure":"learned","arm":"fixed_known_B2_p","is":">=","value":1},
   {"measure":"learned","arm":"fixed_below_calc_p","is":"<","value":1},{"measure":"learned","arm":"fixed_below_B1_p","is":"<","value":1},
   {"measure":"conns_end","arm":"calc_p","is":"<=","than_arm":"fixed_known_calc_p","times":1.0},{"measure":"conns_end","arm":"B1_p","is":"<=","than_arm":"fixed_known_B1_p","times":1.0}]},
 arms={"calc_p":"calculator, product neurons: grown then removed","calc_a":"calculator, adding neurons","B1_p":"bracket task 1, product","B1_a":"bracket task 1, adding","B2_p":"bracket task 2, product, two layers","B2_a":"bracket task 2, adding, two layers",
       "fixed_known_X":"fixed network at the smallest known size, random start","fixed_below_X":"fixed network one neuron smaller"},
 tasks=["calc","B1","B2"], representation="calculator: one-hot a (4), operator (3), b (4); brackets: the bridge layout of work/brackets/data.py; answer = one output node per possible value, a question is right when every output node has the right sign",
 seeds=list(range(9500,9510)),
 budget={"max_steps":8000,"lr":0.03,"optimizer":"Adam full batch, binary cross-entropy per output node","wait":200,"candidates":4,"max_hidden":"16 (24 for B2 adding)","removal":"neurons: 300-step retraining test; connections: no retraining"},
 command="cd growing_networks/work/growrules && "+ENV+"exp.py gr01 --seeds 9500 9501 9502 9503 9504 9505 9506 9507 9508 9509",
 script=W+"exp.py", components={}, notes=COMMON+"hidden_end and conns_end are None (counted as infinite) when the run did not learn. conns_end counts non-zero weights of switched-on neurons plus biases plus output weights and biases; learned is 1 or 0."))

protocol.register(dict(
 id="gr02-which-choices-matter", agent="growrules",
 question="Where a task needs several neurons, which of the choices of finding O2 matter: how a new neuron is started (lined up with the remaining error against random), one neuron at a time against three at once, and the order in which removals are tried?",
 hypothesis="In finding O2 these choices could not be told apart or did not matter when one neuron was enough. On a task that needs 3 to 4 neurons I expect: a lined-up start learns in fewer steps than a random start (random start needs at least 1.3 times the steps); three at a time ends, after removal, with no more neurons than one at a time (removal repairs it) but costs more growing compute; and the order of removal makes no difference to the final number of neurons (within 25 percent).",
 prediction={"all":[
   {"measure":"steps:calc_p","arm":"random_1","is":">=","than_arm":"aligned_1","times":1.3},
   {"measure":"hidden_end:calc_p","arm":"aligned_3","is":"<=","than_arm":"aligned_1","times":1.25},
   {"measure":"hidden_end:B1_p","arm":"aligned_3","is":"<=","than_arm":"aligned_1","times":1.25},
   {"measure":"hidden_end:calc_p","arm":"order_creation","is":"<=","than_arm":"order_importance","times":1.25},
   {"measure":"hidden_end:calc_p","arm":"order_outgoing","is":"<=","than_arm":"order_importance","times":1.25}]},
 arms={"aligned_1":"lined-up start, one at a time","random_1":"random start, one at a time","aligned_3":"lined-up, three at a time","random_3":"random start, three at a time","order_importance":"removal: least important neuron first","order_creation":"removal: oldest first","order_outgoing":"removal: smallest outgoing strength first (the order arms start from a random-start network, wait 100, two neurons added at a time, so surplus neurons exist)"},
 tasks=["calc p","B1 p","B1 a"], representation="as gr01", seeds=list(range(9500,9508)),
 budget={"max_steps":8000,"lr":0.03,"optimizer":"Adam full batch, binary cross-entropy"},
 command="cd growing_networks/work/growrules && "+ENV+"exp.py gr02 --seeds 9500 9501 9502 9503 9504 9505 9506 9507",
 script=W+"exp.py", components={}, notes=COMMON+"steps is None (infinite) if the run did not learn."))

protocol.register(dict(
 id="gr03-cheaper-removal", agent="growrules",
 question="Can the removal tests, which cost about as much as the training, be made cheaper without a larger final network: a test on a third of the questions, several removals at once with put-back, or none of the retraining on connections?",
 hypothesis="Finding O2 (gp10) cut the cost to 11 percent by not retraining before testing a connection. I expect the same here: skipping retraining for connections (R1) costs under half of the full policy R0 and ends within 10 percent of its connections; testing on a third of the questions (R2) and removing a fraction at once with halving on failure (R3) cost under 70 percent of R0; every policy ends with a network that is right on every training question.",
 prediction={"all":[
   {"measure":"remove_cost:calc_p","arm":"R1","is":"<=","than_arm":"R0","times":0.5},
   {"measure":"conns_end:calc_p","arm":"R1","is":"<=","than_arm":"R0","times":1.1},
   {"measure":"remove_cost:calc_p","arm":"R2","is":"<=","than_arm":"R0","times":0.7},
   {"measure":"remove_cost:calc_p","arm":"R3","is":"<=","than_arm":"R0","times":0.7},
   {"measure":"remove_cost:B1_p","arm":"R1","is":"<=","than_arm":"R0","times":0.5},
   {"measure":"conns_end:B1_p","arm":"R1","is":"<=","than_arm":"R0","times":1.1},
   {"measure":"right:calc_p","arm":"R3","is":">=","value":1},{"measure":"right:B1_p","arm":"R2","is":">=","value":1}]},
 arms={"R0":"neurons and connections both by a 300-step retraining test","R1":"neurons by retraining test, connections with no retraining","R2":"both by a 300-step retraining on a random third of the questions, then a check on all","R3":"both by removing a batch at once (half the neurons, a quarter of the connections) and halving the batch when it fails, 300-step retraining test"},
 tasks=["calc p","B1 p"], representation="as gr01 (the same grown networks as in gr01, each copied for every policy)", seeds=list(range(9500,9510)),
 budget={"retrain_steps":300,"retrain_lr":0.01},
 command="(runs inside gr01) cd growing_networks/work/growrules && "+ENV+"exp.py gr01 --seeds 9500 9501 9502 9503 9504 9505 9506 9507 9508 9509 --tag verify",
 script=W+"exp.py", components={}, notes=COMMON+"remove_cost = count of multiplications and additions spent in removal trials; right = 1 if every training question is still right at the end. Runs that did not learn in the growing phase have None."))

protocol.register(dict(
 id="gr04-unseen-questions", agent="growrules",
 question="How far past half of the held-back questions can grow-then-remove be pushed, and on which tasks does nothing help? Compared: a large fixed network (20 neurons), the grown network, the grown-then-removed network, each with a pull toward zero or weight decay, and with a longer wait before adding.",
 hypothesis="Findings M2 and gp06: a network grown from one neuron answers 0.35 to 0.59 of unseen sums where a large network answers 0.03 to 0.05, and a long wait helps; the calculator was at the commonest-answer floor. I expect, with weight decay 0.01: held-back sums at least 0.45 with wait 1,000 and at least 0.05 above wait 200; the large fixed network at most 0.10 on sums; comparisons 0.8 or more. I expect nothing to lift the calculator, bracket task 1 or bracket task 2 more than 0.15 above the commonest-answer floor, with adding or product neurons, and the steady pull toward zero (delete at zero) not to beat weight decay on sums.",
 prediction={"all":[
   {"measure":"held:sumdiff_a","arm":"decay_w1000_R1","is":">=","value":0.45},
   {"measure":"held:sumdiff_a","arm":"decay_w1000","is":">=","than_arm":"decay_w200","times":1.0},
   {"measure":"held:sumdiff_a","arm":"fixed20","is":"<=","value":0.10},
   {"measure":"held:compare_a","arm":"decay_w200_R1","is":">=","value":0.8},
   {"measure":"held:calc_p","arm":"decay_w1000_R1","is":"<=","than_arm":"floor","times":1.0,"stat":"max"},
   {"measure":"held:B1_p","arm":"grow_w1000_R1","is":"<=","value":0.35},
   {"measure":"held:B2_p","arm":"grow_w1000_R1","is":"<=","value":0.35},
   {"measure":"held:sumdiff_a","arm":"pull_w1000_R1","is":"<=","than_arm":"decay_w1000_R1","times":1.0}]},
 arms={"fixed20":"20 neurons present from the start, random start, no growth","grow_w200":"grown, wait 200, no pull","grow_w1000":"grown, wait 1000","decay_wX":"grown with weight decay 0.01 on first-layer weights (as M2)","pull_wX":"grown with a steady pull of 0.0001 per step toward zero on every weight, weights that reach zero deleted, kept for 1,500 steps after the first fit","post_w200":"grown plainly, pull applied only after the first fit","_R1":"the same network after removal (neurons by retraining test, connections without)","floor":"share right if every held-back question is answered with the commonest trained answer"},
 tasks=["sumdiff","compare","calc","B1","B2"], representation="sums and comparisons: three symbol slots, symbol vectors of length 4 shared across slots (as round eight, learned inside the network); the others one-hot as gr01. A third of the questions held back (calculator and brackets: every question whose operator index equals (number after it plus seed mod 3) mod 3).",
 seeds=list(range(9600,9606)),
 budget={"max_steps":"8000 (8000+16*wait with wait 1000)","lr":0.03},
 command="cd growing_networks/work/growrules && "+ENV+"exp.py gr04 --seeds 9600 9601 9602 9603 9604 9605",
 script=W+"exp.py", components={}, notes=COMMON+"held = share of held-back questions right at the end of the stage, among runs that learned every training question (others None, counted as infinite for 'is <=' tests: a run that did not learn counts as failing)."))
print("registered")
