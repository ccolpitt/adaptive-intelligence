"""The fixed set of 30 tasks (chosen 20261216 before any run from the measured difficulty in
growing_networks/work/taskbank/measure_results.json: 12 easiest = lowest median steps with 4+ questions' worth
of structure, 12 around the middle task (295 steps), 6 hard)."""
EASY = ["copy", "not", "and", "or", "same", "different", "and3", "or3", "and4", "majority3", "same_ab", "plus_four"]
MIDDLE = ["mul_check", "will_leave", "equal3", "count3", "n_add_check", "mirror_lr", "sub_check", "echo", "count5",
          "n_max", "mul3", "abs_diff"]
HARD = ["n_add", "add3", "c_all_ops", "B1", "B2", "add4"]
ALL = EASY + MIDDLE + HARD
GROUP = {**{t: "easy" for t in EASY}, **{t: "middle" for t in MIDDLE}, **{t: "hard" for t in HARD}}
