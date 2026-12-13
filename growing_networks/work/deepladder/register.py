import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
TASKS = ["copy","not","and","or","same","different","expr3","equal","less","one_more","add","calc","B1","B2","B3","B4"]
COMMON = dict(agent="deepladder", tasks=TASKS,
    representation="ladder slots, binary numbers (31 inputs), one answer group per task (B1 to B4 share one), cross-entropy, Adam, full batch, at most 8000 steps per task or stage, test every 10 steps unless tuned; compute ledger of ladder16 (multiply-adds, product neuron costs 2(m+1)+1 connections)",
    components={}, seeds=list(range(9200, 9210)), budget={"max_steps_per_stage": 8000, "core": "2"})
SEPNOTE = "Separate side: B2, B3, B4 tuned here (layers 1 or 2, product share per layer 0/0.5/1, rate 0.03/0.1/0.3, sizes 6 to 64; tuning seeds 7100-7102, then cheapest candidate that learned on 20 validation seeds 7200-7219); the other 13 tasks use ladder16's adding-only settings on both sides (they are about 1 percent of the bill)."
protocol.register(dict(id="dl-001-separate-bill-products",
  question="How much lower is the bill of 16 separate networks when product neurons and two layers are allowed, both tuned, than with adding neurons only?",
  hypothesis="Round seven found product networks 6 times cheaper at B2 and B4 alone in work (pr001), but the compute ledger charges a product neuron about twice an adding neuron and ladder16's bill is already tuned, so the bill should fall by at least 10 percent.",
  prediction={"measure": "work", "arm": "sep_any", "is": "<", "than_arm": "sep_add", "times": 0.9},
  arms={"sep_add": "each task alone, adding neurons only, layers/rate/size tuned", "sep_any": "each task alone, product neurons allowed (share per layer tuned), layers/rate/size tuned"},
  command="taskset -c 2 .venv/bin/python growing_networks/work/deepladder/final.py A final_A.jsonl sep_add,sep_any && .venv/bin/python growing_networks/work/deepladder/report_all.py",
  script="growing_networks/work/deepladder/final.py", notes=SEPNOTE, **COMMON))
protocol.register(dict(id="dl-002-ladder-with-products",
  question="With two layers of product neurons allowed on both sides, both tuned, is the whole ladder on one network clearly below 16 separate networks?",
  hypothesis="Products halved the neurons needed by B2 to B4 in pr001, so a shared network with products in layer two should win by more than adding-only did (0.79 to 0.90 in round seven). Clearly means median ratio below 0.8 and below 1 on at least 9 of 10 runs.",
  prediction={"all": [{"measure": "ratio", "arm": "shared_prod", "is": "<", "value": 0.8, "stat": "median"},
                      {"measure": "below_1", "arm": "shared_prod", "is": ">=", "value": 0.9, "stat": "mean"},
                      {"measure": "all_right", "arm": "shared_prod", "is": ">=", "value": 0.9, "stat": "mean"}]},
  arms={"sep_any": "denominator: separate networks, products allowed, tuned", "shared_prod": "one network, easy-to-hard order, weights open, no training of learned tasks, lessons on slipped tasks only (worst 2), shared B answer group; best of: two layers with products in layer 2, both layers, or half-and-half, size and rate tuned on seeds 7100-7102"},
  command="taskset -c 2 .venv/bin/python growing_networks/work/deepladder/final.py A final_A.jsonl && .venv/bin/python growing_networks/work/deepladder/report_all.py",
  script="growing_networks/work/deepladder/final.py", notes="ratio = shared compute / same seed's sep_any bill. " + SEPNOTE, **COMMON))
protocol.register(dict(id="dl-003-tuned-adding-only-ladder",
  question="How far below separate networks does the adding-only ladder network go when the shared side is tuned as hard as the separate side (size, rate, test interval, number of lesson tasks)?",
  hypothesis="ladder16 tuned the shared side on 3 seeds over size and rate only; widening the search (and tuning the test interval and the number of lesson tasks) should push the median ratio below 0.8 with below 1 on at least 9 of 10 runs.",
  prediction={"all": [{"measure": "ratio", "arm": "shared_wide", "is": "<", "value": 0.8, "stat": "median"},
                      {"measure": "below_1", "arm": "shared_wide", "is": ">=", "value": 0.9, "stat": "mean"},
                      {"measure": "all_right", "arm": "shared_wide", "is": ">=", "value": 0.9, "stat": "mean"}]},
  arms={"sep_add": "denominator: separate networks, adding only, tuned", "shared_wide": "one hidden layer of adding neurons, size, rate, test interval and lesson count tuned on seeds 7100-7102"},
  command="taskset -c 2 .venv/bin/python growing_networks/work/deepladder/final.py A final_A.jsonl && .venv/bin/python growing_networks/work/deepladder/report_all.py",
  script="growing_networks/work/deepladder/final.py", notes="ratio = shared compute / same seed's sep_add bill. " + SEPNOTE, **COMMON))
print("registered")
