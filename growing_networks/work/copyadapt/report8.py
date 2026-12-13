"""report8.py [table|cp009]"""
import sys, json
from report1 import *
for x in ("copy_relsub_hf_pc", "copy_relsub_hf_cc_pc", "copy_relsub_hf_cc", "copy_relsub_hf"): NAMES[x] = x
sub = lambda rows, keep: {sd: rows[sd] for sd in rows if sd in keep}
if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "table"; res = {"arms": {}}
    for n in (4, 8, 16):
        p = R("ops", n, "pc"); c = sub(R("ops", n, "cc"), p)
        for a, nm in (("copy_relsub_hf_pc", "pc_ops"), ("copy_relsub_hf_cc_pc", "pc_cc_ops")):
            m = measures(p, a); res["arms"][f"{nm}{n}"] = m
        mc = measures(c, "copy_relsub_hf_cc"); res["arms"][f"cc_ops{n}"] = mc
        print(f"ops {n:2}: x separate: full choosing, full ledger (cp007) n/a | cheap choosing full ledger {med(mc['ratio_sep']):.2f} | full choosing pruned ledger {med(res['arms'][f'pc_ops{n}']['ratio_sep']):.2f} | cheap choosing pruned ledger {med(res['arms'][f'pc_cc_ops{n}']['ratio_sep']):.2f}; memory {med(res['arms'][f'pc_cc_ops{n}']['memory_ratio']):.2f}; right {int(sum(res['arms'][f'pc_cc_ops{n}']['all_right']))}/5")
    for fam, n in (("nested", 4), ("ladder", 16)):
        p = R(fam, n, "pc"); c = sub(R(fam, n, "cc"), p)
        res["arms"][f"pc_cc_{fam}"] = measures(p, "copy_relsub_hf_cc_pc"); res["arms"][f"pc_{fam}"] = measures(p, "copy_relsub_hf_pc"); res["arms"][f"cc_{fam}"] = measures(c, "copy_relsub_hf_cc")
        print(f"{fam} {n}: cheap choosing full ledger {med(res['arms'][f'cc_{fam}']['ratio_sep']):.2f} | full choosing pruned {med(res['arms'][f'pc_{fam}']['ratio_sep']):.2f} | cheap choosing pruned {med(res['arms'][f'pc_cc_{fam}']['ratio_sep']):.2f}; right {int(sum(res['arms'][f'pc_cc_{fam}']['all_right']))}/{len(res['arms'][f'pc_cc_{fam}']['all_right'])}")
    if which == "cp009":
        e = protocol.report("cp009-charge-only-what-is-used", res, notes="Seeds 300-304. Same learner and seeds as cp008 (cc_*), only the ledger differs (pc_*): forward passes, probe and switching-off test charged only over blocks reachable through non-zero columns. Memory is unchanged.", agent="copyadapt"); print(e["verdict"], [(p["verdict"], p.get("left"), p.get("right")) for p in e["judge"]["parts"]])
