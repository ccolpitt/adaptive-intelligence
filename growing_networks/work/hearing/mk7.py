s = open("h004_join.py").read()
s = s.replace('EID = "h004-join-number-beeps-lines"', 'EID = "h007-join-stricter"')
s = s.replace("[8001, 8002, 8003, 8004]", "[8101, 8102, 8103, 8104, 8105, 8106, 8107, 8108]")
s = s.replace('h004_join.py', 'h007_join_stricter.py')
# add middle-count retrieval: rows for counts 2..6 only
s = s.replace("""                ret[f"{ci}>{cj}"] = float((cos.argmax(1) == np.arange(7)).mean())""",
"""                hit = (cos.argmax(1) == np.arange(7))
                ret[f"{ci}>{cj}"] = float(hit.mean()); mid[f"{ci}>{cj}"] = float(hit[1:6].mean())""")
s = s.replace("        ret = {}\n        for ci in CH:", "        ret = {}; mid = {}\n        for ci in CH:")
s = s.replace("out[l] = dict(retrieval=float(np.mean(list(ret.values()))),", "out[l] = dict(retrieval=float(np.mean(list(ret.values()))), middle=float(np.mean(list(mid.values()))),")
s = s.replace("""A.setdefault(f"ret_{l}" if k == "retrieval" else f"ret_{l}_{k}", [])""", """A.setdefault(f"ret_{l}" if k == "retrieval" else f"ret_{l}_{k}", [])""")
a = s.index("    pred = {"); b = s.index("    register(")
s = s[:a] + '''    pred = {"all": [
        {"measure": "ret_h2", "arm": "joint_one", "is": ">", "than_arm": "separate_one", "times": 1.0},
        {"measure": "ret_h2", "arm": "joint_seven", "is": ">", "than_arm": "separate_one", "times": 1.0},
        {"measure": "ret_h2_middle", "arm": "joint_seven", "is": ">=", "value": 0.4},
        {"measure": "ret_h2_middle", "arm": "joint_seven", "is": ">", "than_arm": "separate_one", "times": 1.0},
        {"measure": "ret_h2_middle", "arm": "joint_one", "is": ">", "than_arm": "separate_one", "times": 1.0}]}
''' + s[b:]
a = s.index("    register("); b = s.index("    arms = {")
s = s[:a] + '''    register(args, dict(id=EID, question="Is the join of beeps, lines and number real, or an effect of the order in the answer? Repeat of h004 on eight new seeds, with retrieval also scored on the middle counts 2 to 6, where an ordered code cannot win by matching the ends.",
        hypothesis="h004 gave 0.39 (one-number joint) and 0.45 (seven-output joint) retrieval against 0.31 for networks with nothing shared (chance 0.14); the separate networks score above chance because any ordered code makes the smallest and largest counts match. If the join is real, joint networks beat separate ones on the middle counts too, and the seven-output joint network reaches at least 0.4 there.",
        prediction=pred, arms={"joint_one": "as h004", "joint_seven": "as h004", "separate_one": "as h004"},
        tasks=["name_count_from_number", "name_count_from_beeps", "name_count_from_lines"], seeds=args.seeds, budget={"steps": STEPS, "batch_per_channel": BS},
        command="cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h007_join_stricter.py"), "h007_join_stricter.py")
''' + s[b:]
open("h007_join_stricter.py", "w").write(s)
