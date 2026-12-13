import glob, re, json
from ur import *
rows = []
for f in sorted(glob.glob(str(CACHE / "ev_*.json"))):
    m = re.match(r"ev_(.+)_(\d+)_(\w+)\.json", os.path.basename(f)); fam, n, tag = m.group(1), int(m.group(2)), m.group(3)
    R = jload(f)["rows"]; sm = summarize(R); sh = jload(CACHE / f"sh_{fam}_{n}_{tag}.json")
    rows.append((fam, n, tag, sm, sh))
rows.sort(key=lambda r: (r[0], r[1], r[2]))
print("| family | tasks | order | shared size / step size | ratio (median, range) | runs below 1 | shared all right | separate all right | shared compute | separate compute |")
print("|---|---|---|---|---|---|---|---|---|---|")
for fam, n, tag, sm, sh in rows:
    print(f"| {fam} | {n} | {tag} | {sh['N']} / {sh['lr']} | {sm['ratio_paired_median']:.2f} ({sm['lo']:.2f} to {sm['hi']:.2f}) | {sm['below1']}/10 | {sm['sh_ok']}/10 | {sm['sep_ok']}/10 | {sm['sh_med']:.2e} | {sm['sep_med']:.2e} |")
