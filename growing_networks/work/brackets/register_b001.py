import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="b001-multiplying-connection-size", agent="brackets",
 question="If each hidden neuron's output is multiplied by a signed gate (-1 to +1) computed from the operator inputs (and bracket-shape input), how many fewer hidden neurons and how much less compute do the calculator and bracket tasks B1, B2, B3, B4 need?",
 hypothesis="An adding-only neuron cannot let the operator choose what is done to a and b, so it needs a separate circuit per operator; a gate by operator makes each neuron a different function per operator and should cut the neurons needed.",
 prediction={"all":[
   {"measure":"smallest_neurons:B3","arm":"gate","is":"<","than_arm":"add","times":0.7},
   {"measure":"compute:B3","arm":"gate","is":"<","than_arm":"add","times":1.0}]},
 arms={"add":"two hidden layers (layer 2 reads inputs and layer 1), tanh, no gate","gate":"same plus a signed gate per hidden neuron from the operator (and shape) inputs only"},
 tasks=["calc","B1","B2","B3","B4"], representation="one-hot per value (a,op,b,...,shape), answer node per value, cross-entropy per node",
 seeds=list(range(100,110)),
 budget={"max_steps":8000,"lr":0.03,"optimizer":"Adam, full batch","sizes":"1,2,3,4,5,6,8,10,12,16,20,24,32,48,64"},
 command="taskset -c 0 .venv/bin/python growing_networks/work/brackets/b001_smallest.py",
 script="growing_networks/work/brackets/b001_smallest.py",
 components={}, notes="Registered about 8 minutes after the sweep started (the first calc sizes were already running); nothing was changed after seeing results. Smallest = first size in the list with at least 8 of 10 runs learning every question."))
