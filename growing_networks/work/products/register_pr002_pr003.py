import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="pr002-growth-tests", agent="products",
 question="When a growth rule may add an adding or a product neuron on a stall, do two better tests (a longer trial before judging; fall in loss per unit of trial work) choose product neurons more often than the p003 test, and end with a smaller or cheaper network than always adding?",
 hypothesis="The p003 test (150-step trial, loss fall per connection added) favours the adding neuron because that neuron costs about half the connections and a product neuron starts slowly (its two sums start small, so their product starts near zero). A longer trial (600 steps) lets the product neuron take off, so it should choose products far more often. Scoring by loss fall per unit of trial work does not remove the cost bias and should not help. Ignoring cost (s3) shows how much of the bias is the cost term.",
 prediction={"all":[
   {"measure":"share_prod:P8V2","arm":"s1","is":">","than_arm":"s0","times":1.5},
   {"measure":"share_prod:calc","arm":"s1","is":">","than_arm":"s0","times":1.5},
   {"measure":"hidden:P8V2","arm":"s1","is":"<","than_arm":"add","times":0.8},
   {"measure":"share_prod:P8V2","arm":"s2","is":"<=","than_arm":"s1","times":1.0}]},
 arms={"add":"always add an adding neuron","prod":"always add a product neuron","s0":"p003 rule: 150-step trial, fall / connections added","s1":"600-step trial, fall / connections added","s2":"150-step trial, fall / trial work","s3":"150-step trial, fall in loss only (cost ignored)"},
 tasks=["B1","calc","P8V2"], representation="one-hot items and pointer; brackets layouts",
 seeds=list(range(500,510)),
 budget={"max_hidden":24,"max_steps":12000,"stall":"loss fell < 1% in 200 steps","lr":0.03,"optimizer":"Adam, restarted at each growth"},
 command="taskset -c 3 .venv/bin/python growing_networks/work/products/pr002_growth.py",
 script="growing_networks/work/products/pr002_growth.py",
 components={}, notes="Work counts every step (trial steps too) times questions times connections. Descriptive diagnosis in pr002a_diagnose.py (not registered). Uses pointer's pnet.py unchanged."))
protocol.register(dict(
 id="pr003-held-back-products", agent="products",
 question="On the calculator and B1, when operator-and-number pairings are held back, do product neurons answer them better than adding neurons and than the two baselines?",
 hypothesis="A product neuron can compute a*b from the two inputs, a rule that holds at every number, so on held-back pairings it should do better than adding neurons, which fit each pairing separately. But with only a few pairings to learn from, the product neuron can still fit the trained questions in other ways, so I expect better than the baselines but not near 1.00 (the pointer task without a softmax group scored 0.00).",
 prediction={"all":[
   {"measure":"heldacc:calc","arm":"prod_double","is":">","than_arm":"add_double","times":1.2},
   {"measure":"heldacc:B1","arm":"prod_double","is":">","than_arm":"add_double","times":1.2},
   {"measure":"heldacc:calc","arm":"prod_double","is":">","than_arm":"nearest","times":1.0},
   {"measure":"heldacc:calc","arm":"prod_double","is":"<","value":0.95}]},
 arms={"add_small":"adding, smallest size from p005","add_double":"adding, twice that","prod_small":"product, smallest size","prod_double":"product, twice that","floor":"always the commonest trained answer","nearest":"copy the nearest trained question"},
 tasks=["calc","B1"], representation="brackets layouts (one-hot)",
 seeds=list(range(400,410)),
 budget={"max_steps":8000,"lr":0.03,"optimizer":"Adam full batch","held_back":"every question whose operator index equals (b mod 3)"},
 command="taskset -c 3 .venv/bin/python growing_networks/work/products/pr003_held_back.py",
 script="growing_networks/work/products/pr003_held_back.py",
 components={}, notes="Held 12 of 48 (calc) and 9 of 27 (B1). Score among runs that learned every trained question."))
