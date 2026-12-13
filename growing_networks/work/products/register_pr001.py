import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="pr001-two-layers-of-products", agent="products",
 question="Do product neurons in two layers learn the bracket tasks B2, B3 and B4 in a smaller network, with less compute per question, than two layers of adding neurons?",
 hypothesis="One layer of products makes a product of two sums (degree two) and cannot form three terms, so it fails on B2. A second layer of product neurons reads the first layer, so it can form products of products (degree four), enough for three terms. So two product layers should learn B2 to B4 with fewer neurons than two adding layers, and they should do it with fewer connections per question even though each product neuron costs about twice an adding neuron.",
 prediction={"all":[
   {"measure":"neurons_needed:B2","arm":"pp","is":"<","than_arm":"aa","times":0.5},
   {"measure":"neurons_needed:B3","arm":"pp","is":"<","than_arm":"aa","times":0.5},
   {"measure":"neurons_needed:B4","arm":"pp","is":"<","than_arm":"aa","times":0.5},
   {"measure":"compute:B2","arm":"pp","is":"<","than_arm":"aa","times":1.0},
   {"measure":"neurons_needed:B2","arm":"p1","is":">","than_arm":"pp","times":2.0}]},
 arms={"aa":"two layers, adding neurons only (control)","pp":"two layers of product neurons","pa":"product layer 1, adding layer 2","ap":"adding layer 1, product layer 2","mm":"each layer half adding, half product","p1":"one layer of product neurons (the round-six form)"},
 tasks=["B2","B3","B4","B1","calc"], representation="the layouts of growing_networks/work/brackets/data.py",
 seeds=list(range(100,110)),
 budget={"max_steps":8000,"lr":0.03,"optimizer":"Adam full batch","sizes":"1,2,3,4,5,6,8,10,12,16,20,24,32,48,64 hidden neurons, split N//2 and the rest"},
 command="taskset -c 3 .venv/bin/python growing_networks/work/products/pr001_two_layers.py",
 script="growing_networks/work/products/pr001_two_layers.py",
 components={}, notes="Private code pnet2.py (two layers; layer 2 reads inputs and layer 1). Per-seed measure = first size at which that seed learned every question, as in p005. neurons_needed is per-seed so 'compute' is connections at that size."))
