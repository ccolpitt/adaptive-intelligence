import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="p005-product-on-calculator", agent="pointer",
 question="Does a true product of two weighted sums pay on the calculator task and on B1 and B2 (fewer hidden neurons or fewer connections per question than adding only), where the signed gate did not?",
 hypothesis="The calculator needs a times b for one operator and a plus b or a minus b for the others. A product neuron can form a*b directly, so it should need fewer neurons than adding neurons on the calculator, but its two sums cost twice the connections, so the saving in compute is small or negative. On B1 and B2 the same holds more weakly.",
 prediction={"all":[
   {"measure":"neurons_needed:calc","arm":"prod","is":"<","than_arm":"add","times":0.8},
   {"measure":"compute:calc","arm":"prod","is":"<","than_arm":"add","times":1.0},
   {"measure":"compute:B1","arm":"prod","is":"<","than_arm":"add","times":1.0},
   {"measure":"neurons_needed:B2","arm":"prod","is":"<","than_arm":"add","times":1.0}]},
 arms={"add":"one hidden layer, tanh","gate":"tanh neurons with a signed gate from the operator inputs","prod":"product neurons, both sums read all inputs","prodq":"product neurons, second sum reads only the operator inputs"},
 tasks=["calc","B1","B2"], representation="the layouts of growing_networks/work/brackets/data.py (one-hot values and operators)",
 seeds=list(range(100,110)),
 budget={"max_steps":8000,"lr":0.03,"optimizer":"Adam full batch","sizes":"1,2,3,4,5,6,8,10,12,16,20,24,32,48"},
 command="taskset -c 4 .venv/bin/python growing_networks/work/pointer/p005_calc.py",
 script="growing_networks/work/pointer/p005_calc.py",
 components={}, notes="One hidden layer, so sizes are not comparable with the two-layer sizes of brackets (b001); the adding-only arm here is the control."))
protocol.register(dict(
 id="p006-held-back-pairings", agent="pointer",
 question="On the pointer task with three item values, when for pointer j the value j mod 3 is never the answer in training, do the networks answer those held-back combinations, beside the two baselines (commonest answer, nearest trained question)?",
 hypothesis="Flat networks (adding, gate, product), whose neurons are wired per position, memorise: on held-back combinations they stay near the baselines. A circuit with one shared score-and-pass-along step at every position (query, key, softmax, shares times contents) has to learn selection, because the value-to-answer path is the same at every position, so it answers the held-back combinations.",
 prediction={"all":[
   {"measure":"heldacc:k4","arm":"attn_softmax","is":">=","value":0.95},
   {"measure":"heldacc:k8","arm":"attn_softmax","is":">=","value":0.95},
   {"measure":"heldacc:k4","arm":"add_double","is":"<=","value":0.6},
   {"measure":"heldacc:k4","arm":"prod_double","is":"<=","value":0.6},
   {"measure":"heldacc:k4","arm":"gate_double","is":"<=","value":0.6}]},
 arms={"attn_softmax":"shared score circuit with softmax, d=3","attn_sigmoid":"same with a sigmoid per score","add_small":"adding, p001 smallest size","add_double":"adding, twice that","gate_small":"gate, smallest","gate_double":"gate, twice","prod_small":"product, smallest","prod_double":"product, twice","floor":"always the commonest trained answer","nearest":"copy the nearest trained question"},
 tasks=["P4V3","P8V3"], representation="items one-hot; pointer one-hot (flat nets) or 3-bit code (attention arms); the held-back questions are identical",
 seeds=list(range(400,410)),
 budget={"max_steps":4000,"lr":0.03,"optimizer":"Adam full batch","held_back":"every question whose named item has value (pointer mod 3)"},
 command="taskset -c 4 .venv/bin/python growing_networks/work/pointer/p006_held_back.py",
 script="growing_networks/work/pointer/p006_held_back.py",
 components={}, notes="Flat nets are run at k=4 only; k=8 (52488 questions) only for the attention arms and the baselines. Sizes of the flat nets come from p001 (smallest at P4V3, fallback 16)."))
