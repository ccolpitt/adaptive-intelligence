"""report3.py [table|cp003]"""
import sys, json
from report1 import *
rows = R("ladder", 16, "lad"); ARMS = ["fresh_w", "frozen", "copy_frozenrel", "copy_related", "copy_related_fc", "copy_allhidden", "copy_lastnetr"]
NAMES.update({x: x for x in ARMS})


def ref():
    out = {}
    try:
        for l in open(C + "ladder_ref_rows.jsonl"):
            r = json.loads(l); out.setdefault(r["seed"], {}).setdefault(r["arm"], []).append(r)
    except FileNotFoundError: return {}
    res = {}
    for sd, d in out.items():
        if "sep_add" in d and "shared_l1" in d and len(d["sep_add"]) == 16:
            res[sd] = dict(open=d["shared_l1"][0]["work"], sep=sum(x["work"] for x in d["sep_add"]), ok=d["shared_l1"][0]["ok"] and all(x["ok"] for x in d["sep_add"]), mem_open=d["shared_l1"][0]["mem"], mem_sep=sum(x["mem"] for x in d["sep_add"]),
                           b3_open=[s["steps"] for s in d["shared_l1"][0]["stages"] if s["task"] == "B3"][0], b3_sep=[x["steps"] for x in d["sep_add"] if x["task"] == "B3"][0])
    return res


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "table"
    table(rows, ARMS)
    rf = ref()
    if rf:
        print("deepladder ledger (reference, same seeds): open weights / separate tuned: median ratio %.2f, right %d/%d, memory ratio %.2f, B3 steps open %s separate %s" % (
            float(np.median([v["open"] / v["sep"] for v in rf.values()])), sum(v["ok"] for v in rf.values()), len(rf), float(np.median([v["mem_open"] / v["mem_sep"] for v in rf.values()])),
            np.median([v["b3_open"] for v in rf.values()]), np.median([v["b3_sep"] for v in rf.values()])))
    if which == "cp003":
        res = {"arms": {x: measures(rows, x) for x in ARMS if x in rows[sorted(rows)[0]]}}
        notes = ("Seeds 300-309; copy_allhidden and copy_lastnetr only on 300-302. separate = fresh_w in decide's ledger. Reference in deepladder's ledger on the same seeds (open weights, 64 neurons, one layer, lessons, against tuned separate networks): "
                 + (("median ratio %.2f, all right %d/%d" % (float(np.median([v["open"] / v["sep"] for v in rf.values()])), sum(v["ok"] for v in rf.values()), len(rf))) if rf else "not run"))
        e = protocol.report("cp003-ladder-copy", res, notes=notes, agent="copyadapt"); print(e["verdict"], [(p["verdict"], p.get("left"), p.get("right")) for p in e["judge"]["parts"]])
