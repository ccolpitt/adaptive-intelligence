import sys; sys.path.insert(0,"/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="p007-mixed-no-penalty", agent="pointer",
 question="Control for p002: the L1 penalty on weights may favour product neurons for a reason unrelated to selection (a product of two small weights is a small price for a large output). With no penalty at all, which kind is left after training 8 adding + 8 product neurons and removing every unneeded one?",
 hypothesis="Product neurons are still kept more often than adding neurons at k=8, because fewer of them are needed, so the preference in p002 is not only the penalty's doing.",
 prediction={"all":[{"measure":"kept:P8V2:l1=0.0","arm":"kept_prod","is":">=","than_arm":"kept_add","times":1.0}]},
 arms={"kept_add":"adding neurons left","kept_prod":"product neurons left","control":"accuracy before removal"},
 tasks=["P4V3","P8V2"], representation="one-hot items and pointer", seeds=list(range(200,210)),
 budget={"steps":3000,"lr":0.03,"optimizer":"Adam full batch","l1":0},
 command="taskset -c 4 .venv/bin/python growing_networks/work/pointer/p007_mixed_control.py",
 script="growing_networks/work/pointer/p007_mixed_control.py", components={},
 notes="Same script as p002 with the penalty set to 0. Removal order is by smallest outgoing weight, which with no penalty is not a cost-based choice; read the result with that in mind."))
