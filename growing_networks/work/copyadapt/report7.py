"""report7.py [table|cp008]"""
import sys, json
from report1 import *
from report4 import srat
A = "copy_relsub_hf_cc"; NAMES[A] = A
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "table"; res = {"arms": {}}
    for n in (4, 8, 16):
        rows = R("ops", n, "cc"); m = measures(rows, A); m["stage_steps_ratio"] = srat(rows, A); res["arms"][f"cc_ops{n}"] = m
        hf = R("ops", n, "hf"); mh = measures(hf, "copy_relsub_hf")
        ch = [sum(s.get("choose_work", 0) for s in rows[sd][A]["stages"]) / rows[sd][A]["compute"] for sd in rows]
        print(f"ops {n:2}: cheap choosing x separate {med(m['ratio_sep']):6.2f} (cp007 full choosing {med(mh['ratio_sep']):6.2f}); memory {med(m['memory_ratio']):.2f}; choosing share {med(ch):.2f}; right {int(sum(m['all_right']))}/{len(m['all_right'])}; later-task steps ratio {med(m['stage_steps_ratio']):.2f}")
    for fam, n in (("nested", 4), ("ladder", 16)):
        rows = R(fam, n, "cc"); m = measures(rows, A); res["arms"]["cc_" + fam] = m
        hf = R(fam, n, "hf"); mh = measures(hf, "copy_relsub_hf"); res["arms"]["hf_" + fam] = mh
        ch = [sum(s.get("choose_work", 0) for s in rows[sd][A]["stages"]) / rows[sd][A]["compute"] for sd in rows]
        print(f"{fam} {n}: cheap choosing x separate {med(m['ratio_sep']):.2f} (full choosing {med(mh['ratio_sep']):.2f}); memory {med(m['memory_ratio']):.2f}; choosing share {med(ch):.2f}; right {int(sum(m['all_right']))}/{len(m['all_right'])}")
    if which == "cp008":
        e = protocol.report("cp008-cheaper-choosing", res, notes="Seeds 300-304 on ops, 300-309 on B1..B4 and ladder; ratios against fresh_w on the same seed; hf_* = cp007's arm with full choosing.", agent="copyadapt"); print(e["verdict"], [(p["verdict"], p.get("left"), p.get("right")) for p in e["judge"]["parts"]])
