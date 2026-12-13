import sys
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
TASKS = ["copy","not","and","or","same","different","expr3","equal","less","one_more","add","calc","B1","B2","B3","B4"]
COMMON = dict(agent="ladder16", tasks=TASKS,
    representation="ladder slots, binary numbers (31 inputs), one answer group per task, cross-entropy, Adam, full batch, at most 8000 steps per task or stage, test every 10 steps",
    components={})
protocol.register(dict(id="l16-001-separate-bill-tuned",
  question="How cheap can 16 separate networks be made when size (2 to 128 hidden neurons), learning rate (0.01, 0.03, 0.1) and one or two hidden layers are all tuned per task?",
  hypothesis="Round six sized separate networks on one hidden layer and one learning rate. Tuning layers and learning rate per task should lower the separate bill by at least 10 percent against that fixed recipe (one hidden layer, 40 neurons, rate 0.03 for every task).",
  prediction={"measure": "work", "arm": "tuned", "is": "<", "than_arm": "fixed_40_1layer", "times": 0.9},
  arms={"tuned": "each task alone at the cheapest (layers, rate, size) among settings where all 3 tuning runs (seeds 7100-7102) learn every question; sizes tried 128 down to 2 until a size fails",
        "fixed_40_1layer": "each task alone, one hidden layer of 40 neurons, rate 0.03"},
  seeds=list(range(8000, 8010)), budget={"max_steps_per_task": 8000, "core": "0"},
  command="taskset -c 0 .venv/bin/python growing_networks/work/ladder16/final.py",
  script="growing_networks/work/ladder16/final.py", notes="Summed compute of the 16 tasks per seed (multiply-adds, ledger in l16.py).", **COMMON))
protocol.register(dict(id="l16-002-ladder-ratio",
  question="Can all 16 tasks of the task ladder be taught to one network for clearly less total compute than 16 separate networks, every task right on every question at the end?",
  hypothesis="Round six: four bracket tasks 0.71 to 0.85 times with two layers, easy-to-hard order and lazy lessons; the chooser learner gave 1.03 on 16 tasks. The three large bracket tasks are 99 percent of the bill on both sides, so combining the milestone learner with the whole ladder should give a median ratio below 0.9.",
  prediction={"all": [{"measure": "ratio", "arm": "shared", "is": "<", "value": 0.9},
                      {"measure": "below_1", "arm": "shared", "is": ">=", "value": 0.8, "stat": "mean"},
                      {"measure": "all_right", "arm": "shared", "is": ">=", "value": 0.9, "stat": "mean"}]},
  arms={"separate": "tuned separate networks (l16-001)", "shared": "one network, two hidden layers, weights open, easy-to-hard order, no training of tasks already learned, lessons only on old tasks a test shows slipped (worst 2), size and rate tuned on seeds 7100-7102"},
  seeds=list(range(8000, 8010)), budget={"max_steps_per_stage": 8000, "core": "0"},
  command="taskset -c 0 .venv/bin/python growing_networks/work/ladder16/final.py",
  script="growing_networks/work/ladder16/final.py", notes="ratio = shared run's compute divided by the same seed's summed separate compute. Evaluation seeds 8000-8009 were not used for tuning.", **COMMON))
protocol.register(dict(id="l16-003-which-part-matters",
  question="Which ingredient of the shared learner carries the saving: two layers, lazy lessons, easy-to-hard order, or the size?",
  hypothesis="Removing any one of two layers, lazy lessons or easy-to-hard order raises the ratio; reverting order to random raises it most.",
  prediction={"all": [{"measure": "ratio", "arm": "random_order", "is": ">", "than_arm": "shared", "times": 1.0},
                      {"measure": "ratio", "arm": "lessons_every_step", "is": ">", "than_arm": "shared", "times": 1.0},
                      {"measure": "ratio", "arm": "one_layer", "is": ">", "than_arm": "shared", "times": 1.0},
                      {"measure": "ratio", "arm": "smaller_half", "is": ">", "than_arm": "shared", "times": 1.0}]},
  arms={"shared": "main arm of l16-002", "one_layer": "one hidden layer, size and rate retuned", "lessons_every_step": "the two worst old tasks trained at every step (slipped or not), retuned",
        "random_order": "a random order of the 16 tasks per seed, retuned", "smaller_half": "main arm with half the hidden neurons"},
  seeds=list(range(8000, 8010)), budget={"max_steps_per_stage": 8000, "core": "0"},
  command="taskset -c 0 .venv/bin/python growing_networks/work/ladder16/final.py",
  script="growing_networks/work/ladder16/final.py", notes="Ratios use the l16-001 tuned separate bill of the same seed.", **COMMON))
protocol.register(dict(id="l16-004-product-neurons",
  question="Does replacing hidden neurons by product neurons (on both sides, each retuned) move the ladder ratio?",
  hypothesis="Product neurons halved the calculator and B1 but fail on B2, so on the whole ladder (99 percent in B2 to B4) the ratio will not move by more than 0.1.",
  prediction={"all": [{"measure": "ratio_gap", "arm": "prod50", "is": "<", "value": 0.1, "stat": "median"},
                      {"measure": "ratio_gap", "arm": "prod100", "is": "<", "value": 0.1, "stat": "median"}]},
  arms={"prod50": "half of each hidden layer product neurons, both sides retuned", "prod100": "all hidden neurons product neurons, both sides retuned"},
  seeds=list(range(8000, 8010)), budget={"max_steps_per_stage": 8000, "core": "0"},
  command="taskset -c 0 .venv/bin/python growing_networks/work/ladder16/final_prod.py",
  script="growing_networks/work/ladder16/final_prod.py", notes="ratio_gap = absolute difference between the product arm's ratio and the all-tanh ratio of the same seed.", **COMMON))
print("registered")
