"""jrun.py FAMILY NTASKS SEEDS OUTFILE ARMS   (joinsmall). Rows resumable, seed -> arm. Arms: fresh_w, sep_g, grp (growshared, read only, round-two settings),
and jg arms named in ARMS below (jg.py learner). OUTFILE is written inside this folder only."""
import sys, os, json, time
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared")
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared")
import final, run, gg
import jg
ARMS = {
  # separate networks with the part learner's code: every task its own group
  "sep_j": dict(thr=0.0),
  "jall": dict(),                                              # groups, copy test, part = whole group (the round-ten rule on this code)
  "jprobe16": dict(part_rule="probe", join_test="both"),
  "jcorr16": dict(part_rule="corr"),
  "jdonor16": dict(part_rule="donor"),
  "jfit": dict(part_rule="fit", join_test="both"),
}
FINAL = {  # chosen on tuning seeds 1000-1007 only
  "nested": dict(lr=0.1, grow=24, n0=16, lr_shared=1.0, lesson_every=4, thr=0.2, warm_join=0, probe_steps=5, qcheck=16),
  "ladder": dict(lr=0.07, grow=24, n0=16, lr_shared=1.0, lesson_every=2, thr=0.2, warm_join=0, probe_steps=5, qcheck=16),
  "ops":    dict(lr=0.1, grow=8, n0=8, lr_shared=1.0, lesson_every=4, thr=0.2, warm_join=0, warm=0, probe_steps=5, qcheck=16),
}
ALIAS = {
  "jpart_fit": dict(part_rule="fit", join_test="copy", widen=16),
  "jpart_corr": dict(part_rule="corr", part_n0=24, widen=16),
  "jpart_probe": dict(part_rule="probe", join_test="both", part_n0=24, widen=16),
  "j_lr05": dict(lr_shared=0.5), "j_lock": dict(lr_shared=0.0, grow_join=8), "j_les1": dict(lesson_every=1), "j_head20": dict(head_steps=20),
}
def get_hp(arm, fam):
    if arm in ALIAS:
        hp = get_hp("jfinal", fam); hp.update(ALIAS[arm]); return hp
    if arm.split("@")[0] in ("jfinal", "sepfinal"):
        hp = dict(jg.HPJ, **FINAL[fam])
        if arm.startswith("sepfinal"): hp["thr"] = 0.0
        if "@" in arm: hp.update(json.loads(arm.partition("@")[2]))
        return hp
    sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared")
    base = dict(jg.HPJ)
    pass
    if fam in ("nested", "ladder"):
        st = json.load(open(H + "/../growshared/settings_r2.json"))[fam]
        c = st["grp"] if arm != "sep_j" else st["sep_g"]
        base.update(lr=c["lr"], grow=c["grow"], n0=c["n0"], lesson_every=c.get("lesson_every", 1), lr_shared=c["lr_old"])
    name, _, extra = arm.partition("@")
    base.update(ARMS.get(name, {}))
    if extra: base.update(json.loads(extra))
    return base
def main(fam, n, seeds, out, arms):
    pass
    from crun import run_arm, UC
    tasks = run.get_tasks(fam, n); state = {"shared_cfg": json.load(open(UC / "sh_a_brackets_4_easy_hard.json"))}
    rows = json.load(open(out)) if os.path.exists(out) else {}
    pass
    for sd in seeds:
        cur = rows.get(str(sd), {})
        for arm in arms:
            if arm in cur: continue
            t0 = time.time()
            if arm == "fresh_w": cur[arm] = run_arm("fresh_w", fam, n, tasks, sd, {}, state)
            elif arm in ("sep_g", "grp") and fam in ("nested", "ladder"):
                r = gg.teach_groups(tasks, sd, final.hp_for2(arm, fam)); cur[arm] = dict(all_ok=r["all_ok"], compute=r["compute"], memory=r["memory"], N=r["N"], bill=r["bill"], stages=r["stages"], groups=r["groups"])
            elif arm == "sep_g":     # other families: sep_g settings of the nested family
                r = gg.teach_groups(tasks, sd, final.hp_for2("sep_g", "nested")); cur[arm] = dict(all_ok=r["all_ok"], compute=r["compute"], memory=r["memory"], N=r["N"], bill=r["bill"], stages=r["stages"], groups=r["groups"])
            else:
                r = jg.teach(tasks, sd, get_hp(arm, fam)); cur[arm] = dict(all_ok=r["all_ok"], compute=r["compute"], memory=r["memory"], N=r["N"], bill=r["bill"], stages=r["stages"], groups=r["groups"], perq=r["perq"], perq_all=r["perq_all"])
            cur[arm]["seconds"] = time.time() - t0; rows[str(sd)] = cur; json.dump(rows, open(out, "w"))
        print(fam, sd, {a: "%.2e" % cur[a]["compute"] for a in arms if a in cur}, flush=True)
    return rows
if __name__ == "__main__":
    fam, n = sys.argv[1], int(sys.argv[2]); seeds = [int(s) for s in sys.argv[3].split(",")]; out = H + "/" + sys.argv[4]; arms = sys.argv[5].split(";")
    main(fam, n, seeds, out, arms)
