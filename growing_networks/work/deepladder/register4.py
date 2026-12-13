import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
TASKS = ["copy","not","and","or","same","different","expr3","equal","less","one_more","add","calc","B1","B2","B3","B4"]
protocol.register(dict(id="dl-004-why-products-lose-shared", agent="deepladder", tasks=TASKS,
  question="Why do product neurons not help the shared ladder network: do lessons on old tasks disturb them more, or is it the size of the shared network?",
  hypothesis="Two readings. (a) Lessons disturb product neurons more: the share of compute spent on lessons on old tasks is higher in the two-layer product network than in the two-layer adding network of the same design. (b) Size: product networks learn B4 in more steps than adding ones, so the same steps are charged at the larger size a shared network needs. I saw the A-seed rows (lessons share 0.38 against 0.35) before registering, so this is tested on the other seed set, 9300-9309, which has not been looked at.",
  prediction={"all": [{"measure": "lessons_share", "arm": "two_layer_products", "is": ">", "than_arm": "two_layer_adding", "times": 1.0},
                      {"measure": "b4_steps", "arm": "two_layer_products", "is": ">", "than_arm": "two_layer_adding", "times": 1.5}]},
  arms={"two_layer_adding": "shared_l2_00 (two layers, adding only, tuned)", "two_layer_products": "shared_l2_01 (two layers, products in layer 2, tuned)"},
  representation="as dl-001", components={}, seeds=list(range(9300, 9310)), budget={"core": "2"},
  command="cd /local/home/cmcol/projects/adaptive-intelligence && taskset -c 2 .venv/bin/python growing_networks/work/deepladder/final.py B final_B.jsonl shared_l2_00,shared_l2_01 && .venv/bin/python growing_networks/work/deepladder/diag.py final_B.jsonl",
  script="growing_networks/work/deepladder/diag.py", notes="Diagnosis; B4_steps = steps spent on the B4 stage."))
print("ok")
