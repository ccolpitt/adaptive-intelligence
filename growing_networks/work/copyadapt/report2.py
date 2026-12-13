"""report2.py [table|cp004]: cp004 (copy less) from cache/rows_main_nested_4.json and cache/rows_less_nested_4.json."""
import sys, json
from report1 import *
a = R("nested"); b = R("nested", 4, "less")
rows = {sd: dict(a[sd], **{k: v for k, v in b[sd].items() if k not in a[sd]}) for sd in a if sd in b}
ARMS = ["fresh_w", "s1", "shared", "frozen", "copy_frozenrel", "copy_all", "copy_allmerge", "copy_related", "copy_related_fc", "copy_lastlayer", "copy_lastnetr"]
NAMES.update({x: x for x in ARMS})
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "table"
    table(rows, ARMS)
    if which == "cp004":
        res = {"arms": {x: measures(rows, x) for x in ARMS if x not in ("s1",)}}
        notes = ("Seeds 300-309, B1..B4, same ledger as cp001. Results of copy_all and copy_allmerge are cp001's. Extra arms reported not predicted: copy_related_fc, copy_lastlayer, copy_lastnetr, copy_frozenrel. "
                 "Registered prediction parts are judged on medians; see handoff for the table.")
        e = protocol.report("cp004-copy-less", res, notes=notes, agent="copyadapt"); print(e["verdict"], [(p["verdict"], p.get("left"), p.get("right")) for p in e["judge"]["parts"]])
