import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="p004-softmax-group", agent="pointer",
 question="If a group of neurons gets an activation function that turns their scores into shares adding up to one (softmax), and the same small score circuit is applied at every item position, does the pointer task need a network whose number of stored numbers does not grow with k?",
 hypothesis="Flat networks (adding or product neurons that read all items) must grow with k because each position needs its own wiring. A shared score circuit (query from the pointer code times key from the position code, softmax over positions, then shares times item contents) has 2*d*3+1+V stored numbers whatever k is. Softmax matters: with each share passed through a sigmoid on its own (no sum-to-one) or left raw, the circuit needs more or fails.",
 prediction={"all":[
   {"measure":"stored:P8V2","arm":"attn_softmax","is":"<=","value":30},
   {"measure":"stored:P8V2","arm":"attn_softmax","is":"<","than_arm":"add","times":0.25},
   {"measure":"stored_ratio_k8_over_k2","arm":"attn_softmax","is":"<=","value":2.5},
   {"measure":"stored_ratio_k8_over_k2","arm":"add","is":">=","value":3.0},
   {"measure":"size:P8V2","arm":"attn_sigmoid","is":">=","than_arm":"attn_softmax","times":1.0},
   {"measure":"stored:P8V3","arm":"attn_softmax","is":"<=","value":30}]},
 arms={"attn_softmax":"query, key, softmax over positions, shares times contents; size d","attn_sigmoid":"same, shares by sigmoid of each score alone","attn_raw":"same, shares = raw scores (a plain bilinear form)","add":"flat tanh hidden layer reading items and the pointer code","prod":"flat product neurons reading items and the pointer code"},
 tasks=["P2V2","P4V2","P8V2","P2V3","P4V3","P8V3"], representation="items one-hot; pointer as 3-bit code (+1/-1); position tags are the same fixed 3-bit codes",
 seeds=list(range(100,110)),
 budget={"max_steps":4000,"lr":0.03,"optimizer":"Adam full batch","sizes":"flat 1..32; attention d 1..6"},
 command="taskset -c 4 .venv/bin/python growing_networks/work/pointer/p004_softmax.py",
 script="growing_networks/work/pointer/p004_softmax.py",
 components={}, notes="Private code (pnet.py, attn.py). stored_ratio_k8_over_k2 = per seed, stored numbers at P8V2 divided by stored numbers at P2V2 (each at that seed's first successful size)."))
