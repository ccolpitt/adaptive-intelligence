"""choose2.py: from sweep_m_<family>.log pick, for each arm (thr 0 = sep_g, 0.5 = grp, 99 = all1), the setting with the lowest median ratio to fresh_w on the
tuning seeds 600-607 among settings that learned every task on every tuning seed. Writes settings_r2.json."""
import json, re
out = {}
for fam in ("nested", "ladder"):
    best = {}
    for l in open(f"sweep_m_{fam}.log"):
        hp = json.loads(l[:l.index("}") + 1]); m = re.search(r"right (\d+) ratio ([\d.]+) \(([\d.]+), ([\d.]+)\)", l)
        if int(m.group(1)) < 8: continue
        arm = {0.0: "sep_g", 0.5: "grp", 99.0: "all1"}[hp["thr"]]; r = float(m.group(2))
        if arm not in best or r < best[arm][0]: best[arm] = (r, {k: hp[k] for k in ("lr", "grow", "n0", "lr_old")})
    out[fam] = {a: dict(ratio_tuning=v[0], **v[1]) for a, v in best.items()}
json.dump(out, open("settings_r2.json", "w"), indent=1); print(json.dumps(out, indent=1))
