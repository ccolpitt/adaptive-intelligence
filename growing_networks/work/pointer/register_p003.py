import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="p003-growth-chooses", agent="pointer",
 question="When a growth rule may add either an adding neuron or a product neuron on a stall, choosing by fall in loss per connection added, which kind does it add on the pointer task, and does the grown network cost less than growing with adding neurons only?",
 hypothesis="Product neurons cut the loss far more per neuron on a selection task, enough to pay for their doubled connections, so the rule adds mostly product neurons and ends with fewer connections and less total work than the adding-only growth.",
 prediction={"all":[
   {"measure":"share_prod:P8V2","arm":"choose","is":">=","value":0.7},
   {"measure":"conns:P8V2","arm":"choose","is":"<","than_arm":"add","times":0.8},
   {"measure":"work:P8V2","arm":"choose","is":"<","than_arm":"add","times":1.0},
   {"measure":"mastered:P8V2","arm":"choose","is":">=","value":1,"stat":"min"}]},
 arms={"choose":"on a stall try one adding and one product neuron for 150 steps each, keep the one with the larger loss fall per connection added","add":"always add an adding neuron","prod":"always add a product neuron"},
 tasks=["P4V3","P8V2"], representation="one-hot items and pointer",
 seeds=list(range(300,306)),
 budget={"max_hidden":24,"max_steps":12000,"stall":"loss fell < 1% in 200 steps","trial_steps":150,"lr":0.03,"optimizer":"Adam, restarted at each growth"},
 command="taskset -c 4 .venv/bin/python growing_networks/work/pointer/p003_growth.py",
 script="growing_networks/work/pointer/p003_growth.py",
 components={}, notes="Private code. Only 6 seeds because of the single core. Work counts every step (trial steps too) times questions times connections."))
