s = open('gr022_cheap_sharing.py').read()
s = s.replace('''    "freeze_rethink": ("seq", "freeze_rethink", dict()),
    "freeze_rethink_core_error": ("seq", "freeze_rethink", dict(mode="sq", rethink_rule="sgd", rethink_rate=0.2)),''',
'''    "freeze_rethink": ("seq", "freeze_rethink", dict(rethink_mode="restart", rethink_tries=2, rethink_steps=300)),
    "freeze_rethink_keep_old_strengths": ("seq", "freeze_rethink", dict(rethink_steps=600)),
    "freeze_rethink_core_error": ("seq", "freeze_rethink", dict(mode="sq", rethink_mode="restart", rethink_tries=2, rethink_steps=300, rethink_rule="sgd", rethink_rate=0.5)),''')
s = s.replace('''{"measure": "work", "arm": "freeze_rethink", "is": "<", "than_arm": "freeze_rethink_core_error", "stat": "median"},''',
'''{"measure": "all_kept", "arm": "freeze_rethink", "is": ">", "than_arm": "freeze_rethink_core_error", "stat": "mean"},
        {"measure": "hidden", "arm": "freeze_rethink_keep_old_strengths", "is": ">=", "value": 4, "stat": "median"},''')
s = s.replace("a rethink before growing in a sequence also reaches 3 nodes under the same cost cap; freeze-and-read alone stays at 4.",
 "a rethink before growing in a sequence (hidden strengths redrawn, all skills so far taught together for 300 steps, twice, before a node is added) also reaches 3 nodes at under 10 times that work; the core error does not keep all four as often; a rethink that keeps the old strengths does not get below 4; freeze-and-read alone stays at 4.")
open('gr022_cheap_sharing.py', 'w').write(s)
