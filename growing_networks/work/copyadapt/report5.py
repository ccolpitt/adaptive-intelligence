"""report5.py [table|cp006]"""
import sys, json
from report1 import *
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "table"
    rn = R("nested", 4, "relsub"); rl = R("ladder", 16, "relsub")
    print("B1..B4"); NAMES["copy_relsub"] = "copy_relsub"; table(rn, ["fresh_w", "s1", "copy_relsub"]); print("ladder"); table(rl, ["fresh_w", "copy_relsub"])
    if which == "cp006":
        res = {"arms": {"relsub_nested": measures(rn, "copy_relsub"), "fresh_nested": measures(rn, "fresh_w"), "relsub_ladder": measures(rl, "copy_relsub"), "fresh_ladder": measures(rl, "fresh_w")}}
        e = protocol.report("cp006-copy-only-what-is-read", res, notes="Seeds 300-309, same ledger as cp001; ratios against fresh_w on the same seed.", agent="copyadapt"); print(e["verdict"], [(p["verdict"], p.get("left"), p.get("right")) for p in e["judge"]["parts"]])
