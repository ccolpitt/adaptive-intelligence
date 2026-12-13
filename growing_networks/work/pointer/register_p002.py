import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="p002-mixed-keeps", agent="pointer",
 question="A network is given 8 adding neurons and 8 product neurons and a cost on connections. After training and removing every neuron that is not needed, which kind is left on the pointer task?",
 hypothesis="Selection is multiplication, so the product neurons are kept and most adding neurons are removed. The penalty only prices connections (a product neuron has two sums, so costs twice as many), yet product neurons should still win at k=8 where adding neurons need many detectors.",
 prediction={"all":[
   {"measure":"kept:P8V2:l1=0.001","arm":"kept_prod","is":">","than_arm":"kept_add","times":1.5},
   {"measure":"kept:P4V3:l1=0.001","arm":"kept_prod","is":">","than_arm":"kept_add","times":1.0},
   {"measure":"acc:P8V2:l1=0.001","arm":"control","is":">=","value":1.0,"stat":"min"}]},
 arms={"kept_add":"adding neurons left","kept_prod":"product neurons left","control":"accuracy of the whole mixed net after training (1.0 = every question right)"},
 tasks=["P4V3","P8V2"], representation="one-hot items and pointer",
 seeds=list(range(200,210)),
 budget={"steps":3000,"lr":0.03,"optimizer":"Adam full batch","l1":"0.0003 and 0.001 on every weight (prediction judged on 0.001)","start":"8 adding + 8 product neurons"},
 command="taskset -c 4 .venv/bin/python growing_networks/work/pointer/p002_mixed.py",
 script="growing_networks/work/pointer/p002_mixed.py",
 components={}, notes="Private code. Removal is greedy without retraining. The third prediction (every one of 10 runs right before removal at k=8) may fail from the penalty alone; then runs are reported as None."))
