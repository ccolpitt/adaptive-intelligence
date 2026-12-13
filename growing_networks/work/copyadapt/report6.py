"""report6.py [table|cp007]: copy_relsub_hf against copy_relsub (cp005's unrel rows)."""
import sys, json
from report1 import *
from report4 import srat
NAMES.update({"copy_relsub_hf": "copy_relsub_hf", "copy_relsub": "copy_relsub"})
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "table"
    res = {"arms": {}}
    for n in (4, 8, 16):
        lo = R("ops", n, "unrel"); hf = R("ops", n, "hf")
        rows = {sd: dict(hf[sd], copy_relsub=lo[sd]["copy_relsub"]) for sd in hf if sd in lo and "copy_relsub" in lo[sd]}
        for a, tag in (("copy_relsub", "lo"), ("copy_relsub_hf", "hf")):
            m = measures(rows, a); m["stage_steps_ratio"] = srat(rows, a); res["arms"][f"{tag}_ops{n}"] = m
            print(f"ops {n:2} {a:16} right {int(sum(m['all_right']))}/{len(m['all_right'])}  x separate {med(m['ratio_sep']):6.2f}  memory x sep {med(m['memory_ratio']):5.2f}  later-stage steps ratio {med(m['stage_steps_ratio']):5.2f}  combined {0.6*med(m['ratio_sep'])+0.4*med(m['memory_ratio']):6.2f}")
    for fam, n, tag in (("nested", 4, "hf"), ("ladder", 16, "hf")):
        rows = R(fam, n, "hf"); m = measures(rows, "copy_relsub_hf"); res["arms"]["hf_" + fam] = m
        print(f"{fam} {n} copy_relsub_hf right {int(sum(m['all_right']))}/{len(m['all_right'])} x separate {med(m['ratio_sep']):.2f} memory x sep {med(m['memory_ratio']):.2f} B3 steps {med([v for v in m['b3_steps'] if v]):.0f}  combined {0.6*med(m['ratio_sep'])+0.4*med(m['memory_ratio']):.2f}")
    if which == "cp007":
        e = protocol.report("cp007-same-step-size-for-fresh-neurons", res, notes="ops 4/8/16 seeds 300-304; B1..B4 and ladder seeds 300-309; ratios against fresh_w on the same seed; lo = copy_relsub of cp005 on the same seeds.", agent="copyadapt"); print(e["verdict"], [(p["verdict"], p.get("left"), p.get("right")) for p in e["judge"]["parts"]])
