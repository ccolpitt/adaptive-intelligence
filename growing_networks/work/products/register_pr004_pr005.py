import sys; sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
protocol.register(dict(
 id="pr004-found-softmax", agent="products",
 question="Can a growth rule that may add an adding neuron, a product neuron or a softmax group assemble a network that answers held-back pointer pairings, and how much of that generalisation comes from reusing one circuit at every position?",
 hypothesis="Reuse is what generalises. A softmax group whose score circuit and pass-along map are shared across positions answers held-back pairings at about 1.00 (as in p006); with a separate set of numbers per position it learns the trained questions but scores near the floor on held-back ones. A growth rule whose score reads the loss on pairings it did not train on (but not the final test pairings) will choose the group and so generalise; a rule that reads training loss only will prefer cheap flat neurons and score near the floor.",
 prediction={"all":[
   {"measure":"testacc","arm":"grp_ss","is":">=","value":0.9},
   {"measure":"testacc","arm":"grp_ff","is":"<=","value":0.5},
   {"measure":"testacc","arm":"grow_ss","is":">=","value":0.8},
   {"measure":"testacc","arm":"grow_ss_noval","is":"<=","value":0.5},
   {"measure":"testacc","arm":"grow_ff","is":"<=","value":0.5}]},
 arms={"grp_ss":"one group, keys and pass-along map reused at every position","grp_sf":"keys reused, one pass-along map per position","grp_fs":"free keys, one shared pass-along map","grp_ff":"nothing reused","add_big":"16 adding neurons","prod_big":"8 product neurons","grow_ss":"growth rule, 3 kinds, group with reuse, score reads validation-held pairings","grow_ff":"same, group without reuse","grow_none":"same, no group kind","grow_ss_noval":"grow_ss but the score reads train loss only","floor":"commonest trained answer","nearest":"nearest trained question"},
 tasks=["pointer k=4 V=4"], representation="one-hot items (16) and one-hot pointer (4)",
 seeds=list(range(600,610)),
 budget={"max_steps_fixed":4000,"max_steps_grow":12000,"trial_steps":600,"max_parts":12,"lr":0.03,"optimizer":"Adam full batch"},
 command="taskset -c 3 .venv/bin/python growing_networks/work/products/pr004_found_softmax.py",
 script="growing_networks/work/products/pr004_found_softmax.py",
 components={}, notes="Test-held questions: named item's value == pointer index (256 of 1024). Validation-held (rule reads, no training): value == pointer+1 mod 4 (256). Train 512. testacc is among runs that learned every trained question (others None); 'learned' and 'has_group' are also stored."))
protocol.register(dict(
 id="pr005-parity-degree", agent="products",
 question="Is the reason one layer of product neurons fails on three-term tasks that a product has degree two, so that a task needing a degree-three term needs a second layer?",
 hypothesis="n-bit parity of +1/-1 inputs is the single term x1...xn, degree n. One layer of product neurons (degree 2) learns n=2 but not n=3 or 4 up to 24 neurons; two layers of product neurons (degree up to 4) learn n=3 and n=4 with few neurons; adding-only networks learn them but need more neurons than two product layers.",
 prediction={"all":[
   {"measure":"neurons_needed:par2","arm":"p1","is":"<=","value":2},
   {"measure":"neurons_needed:par3","arm":"p1","is":">","value":24},
   {"measure":"neurons_needed:par3","arm":"pp","is":"<=","value":6},
   {"measure":"neurons_needed:par4","arm":"pp","is":"<","than_arm":"aa","times":1.0}]},
 arms={"p1":"one layer of product neurons","pp":"two layers of product neurons","a1":"one layer adding","aa":"two layers adding"},
 tasks=["par2","par3","par4"], representation="n inputs of +1/-1; two answer nodes",
 seeds=list(range(700,710)),
 budget={"max_steps":6000,"lr":0.03,"optimizer":"Adam full batch","sizes":"1..24"},
 command="taskset -c 3 .venv/bin/python growing_networks/work/products/pr005_parity.py",
 script="growing_networks/work/products/pr005_parity.py",
 components={}, notes="Per-seed measure: first size at which the seed got every question right; None counts as infinite (not within 24)."))
