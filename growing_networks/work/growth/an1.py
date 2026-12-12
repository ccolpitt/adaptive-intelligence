import json, numpy as np
d = json.load(open("gr023_results.json"))
res = d["res"]["arms"]
for n in (4, 5):
    for arm in ("freeze_and_read", "freeze_rethink", "one_skill_per_node"):
        A = res[arm]
        g = lambda k: np.median(A[f"n{n}:{k}"])
        print(n, arm, "steps early/late %.0f/%.0f" % (g("steps_early"), g("steps_late")), "new nodes early/late %.2f/%.2f" % (g("newnodes_early"), g("newnodes_late")),
              "work early/late %.2e/%.2e" % (g("work_early"), g("work_late")), "hidden 8/16/32", g("hidden8"), g("hidden16"), g("hidden32"), "conn32", g("conn32"))
    for arm in ("joint_from_start",):
        A = res[arm]; print(n, arm, "hidden", [np.median(A[f"n{n}:hidden{m}"]) for m in (8, 16, 32)], "conn32", np.median(A[f"n{n}:conn32"]), "test_work32", np.median(A[f"n{n}:test_work32"]))
# per-skill steps by position, freeze_and_read
det = d["detail"]
for n in (4, 5):
    rows = [det[f"freeze_and_read|{n}|{s}"] for s in range(3000, 3010)]
    st = np.array([[ (r["steps"] if r["steps"] is not None else 4000) for r in rr] for rr in rows])
    nn = np.array([[r["new_nodes"] for r in rr] for rr in rows])
    print(n, "mean steps by skill block", [round(float(st[:, a:b].mean()), 1) for a, b in ((0,2),(2,5),(5,10),(10,20),(20,27),(27,32))], "frac skills adding a node", [round(float((nn[:, a:b] > 0).mean()), 2) for a, b in ((0,2),(2,5),(5,10),(10,20),(20,27),(27,32))])
