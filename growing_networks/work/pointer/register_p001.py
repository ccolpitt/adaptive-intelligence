import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="p001-pointer-smallest-size", agent="pointer",
 question="On the pointer task (k items, a pointer, answer = the named item), how many hidden neurons and how much compute per question does the smallest network need, with adding only, with the signed gate, and with a true product of two weighted sums, for k = 2, 4, 8?",
 hypothesis="Adding neurons must build one detector per (pointer value, item value) pair, so their number grows with k. A product neuron can multiply the pointer by an item directly, so it needs fewer neurons and fewer connections at large k. The gate multiplies a whole neuron's tanh output by a pointer-set number, which helps less than the product because every neuron still reads all items.",
 prediction={"all":[
   {"measure":"neurons_needed:P8V2","arm":"prod","is":"<","than_arm":"add","times":0.6},
   {"measure":"compute:P8V2","arm":"prod","is":"<","than_arm":"add","times":1.0},
   {"measure":"neurons_needed:P8V2","arm":"gate","is":"<","than_arm":"add","times":0.9},
   {"measure":"neurons_needed:P8V2","arm":"prod","is":"<","than_arm":"gate","times":0.8},
   {"measure":"neurons_needed:P2V2","arm":"add","is":"<=","value":3}]},
 arms={"add":"one hidden layer of tanh neurons","gate":"tanh neurons whose output is multiplied by tanh of a weighted sum of the pointer inputs","prod":"neurons whose output is the product of two weighted sums of all inputs","prodq":"product neurons whose second sum reads only the pointer inputs"},
 tasks=["P2V2","P4V2","P8V2","P2V3","P4V3"], representation="one-hot item values (V inputs per item) and one-hot pointer; one answer node per value, cross-entropy per node",
 seeds=list(range(100,110)),
 budget={"max_steps":4000,"lr":0.03,"optimizer":"Adam full batch","sizes":"1,2,3,4,5,6,7,8,10,12,14,16,20,24,32,48"},
 command="taskset -c 4 .venv/bin/python growing_networks/work/pointer/p001_smallest.py",
 script="growing_networks/work/pointer/p001_smallest.py",
 components={}, notes="Private code (growing_networks/work/pointer/pnet.py), not the shared network 0.3. Gradient of the product neuron checked against finite differences (max difference 1.7e-8) before this run."))
