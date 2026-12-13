"""choose2.py: from the tuning logs pick, for each arm (thr 0 = sep_g, 0.5 = grp, 99 = all1) and family, the setting with the lowest median ratio to fresh_w
on the tuning seeds 600-607 among settings that learned every task on every tuning seed. Writes settings_r2.json (round two)."""
import json, re
LOGS = {"nested": ["sweep_m_nested.log", "sweep_n_nested.log", "sweep_q_nested.log", "sweep_r_nested.log"], "ladder": ["sweep_k.log", "sweep_o_ladder.log", "sweep_s_ladder.log"]}
out = {}; allrows = {}
for fam, logs in LOGS.items():
    best = {}; allrows[fam] = []
    for lg in logs:
        try: lines = open(lg).read().splitlines()
        except FileNotFoundError: continue
        for l in lines:
            if not l.startswith("{"): continue
            hp = json.loads(l[:l.index("}") + 1]); m = re.search(r"right (\d+) ratio ([\d.]+) \(([\d.]+), ([\d.]+)\)", l)
            if not m or int(m.group(1)) < 8 or hp["thr"] not in (0.0, 0.5, 99.0): continue
            arm = {0.0: "sep_g", 0.5: "grp", 99.0: "all1"}[hp["thr"]]; r = float(m.group(2)); cfg = {k: hp.get(k) for k in ("lr", "grow", "n0", "lr_old", "lesson_every")}
            cfg["lr_old"] = cfg["lr_old"] if cfg["lr_old"] is not None else None; cfg["lesson_every"] = cfg["lesson_every"] or 1; allrows[fam].append((arm, r, cfg, lg))
            if arm not in best or r < best[arm][0]: best[arm] = (r, cfg)
    out[fam] = {a: dict(ratio_tuning=v[0], **v[1]) for a, v in best.items()}
json.dump(out, open("settings_r2.json", "w"), indent=1); print(json.dumps(out, indent=1))
