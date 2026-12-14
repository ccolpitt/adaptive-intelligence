import json, numpy as np
rows = json.load(open("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/experts/e001_rows.json"))
for a in ["base", "ever", "small", "curr"]:
    R = [r for r in rows if r["arm"] == a]
    out = {}
    for k in ["kept", "open_mean", "used", "tasks_per_used", "ov_same", "ov_diff", "fire_share", "learn_ratio_final", "learn_ratio_search", "answer_ratio_loop",
              "answer_ratio_task_batch", "answer_ratio_single", "memory_ratio", "time_ratio_batch", "time_ratio_single", "time_selected_vs_dense", "held_acc", "held_open", "held_in_union"]:
        v = [r[k] for r in R]
        out[k] = f"{np.median(v):.3g} ({min(v):.3g}-{max(v):.3g})"
    print(a, out)
r = [r for r in rows if r["arm"] == "base"][0]
print("time sel s/q", r["time"], "sep", r["time_sep"])
print("sep hidden mean", [np.mean(r["sep_hidden"]) for r in rows[::4]], "sep final/search", [(r["sep_final"], r["sep_search"]) for r in rows[::4]])
print("held base", [(r["held_base_majority"], r["held_base_nearest"], r["held_base_commonest"]) for r in rows[:1]])
