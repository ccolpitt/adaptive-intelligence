"""final.py FAMILY SEEDS OUTFILE [arm,arm,...]   (growshared, round ten)  Registered runs. Rows are resumable, keyed seed -> arm.
FAMILY: nested (B1..B4) or ladder (16 tasks). Arms:
  fresh_w   separate networks grown from small with a warm-up (copyadapt/decide's learner, read only)
  fixed     one fixed-size shared network, 64 neurons, weights open, lessons on damaged tasks (round six to eight's learner)  [nested only]
  sep_g     separate networks, this round's grown learner (gg.py with thr = 0: every task its own network)
  all1      ONE grown shared network: every task joins the same network (gg.py thr = 99)
  grp       shared groups: a task joins the group where its starting loss is below 0.5 x ln 2, else starts a group (gg.py thr = 0.5)
  *_g1, *_g4, *_half  the same with neurons added one at a time, four at a time, or by half the size
All grown arms use BASE below (chosen on tuning seeds 600-607, never on 700-709)."""
import sys, json, os, time
sys.dont_write_bytecode = True
import run
from crun import run_arm, UC

BASE = dict(layer="flat", lr=0.1, n0=16, grow=8, warm=10, qwarm=32, test_every=10, check=20, stall=0.9, n_old=1, lr_old=0.5, init_in=0.5, init_out=0.0)
THR = dict(sep=0.0, all1=99.0, grp=0.5)
GROW = {"": 8, "_g1": 1, "_g4": 4, "_half": "half"}


SETTINGS2 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings_r2.json")


def hp_for2(arm, fam):
    """Round-two settings: each arm (and, for _g1 etc., the same arm) with its own tuned lr, growth step, start size, chosen per family on tuning seeds 600-607."""
    st = json.load(open(SETTINGS2))[fam]; base = arm
    for k in ("_g1", "_g4", "_half"):
        if arm.endswith(k): base = arm[:-len(k)]
    c = st[base]; return dict(BASE, thr=THR[{"sep_g": "sep", "all1": "all1", "grp": "grp"}[base]], lr=c["lr"], grow=c["grow"], n0=c["n0"], lr_old=c["lr_old"], lesson_every=c.get("lesson_every", 1))


def hp_for(arm):
    suf = ""
    for k in ("_g1", "_g4", "_half"):
        if arm.endswith(k): suf = k; arm = arm[:-len(k)]
    kind = {"sep_g": "sep", "all1": "all1", "grp": "grp"}[arm]
    return dict(BASE, thr=THR[kind], grow=GROW[suf])


def main(fam, seeds, out, arms, rnd=1):
    n = 4 if fam == "nested" else 16
    tasks = run.get_tasks(fam, n); state = {"shared_cfg": json.load(open(UC / "sh_a_brackets_4_easy_hard.json"))}
    rows = json.load(open(out)) if os.path.exists(out) else {}
    import gg
    for sd in seeds:
        cur = rows.get(str(sd), {})
        for arm in arms:
            if arm in cur: continue
            t0 = time.time()
            if arm in ("fresh_w", "fixed"):
                cur[arm] = run_arm("fresh_w" if arm == "fresh_w" else "shared", fam, n, tasks, sd, {}, state)
            else:
                r = gg.teach_groups(tasks, sd, hp_for2(arm, fam) if rnd == 2 else hp_for(arm)); cur[arm] = dict(all_ok=r["all_ok"], compute=r["compute"], memory=r["memory"], N=r["N"], bill=r["bill"], stages=r["stages"], groups=r["groups"])
            cur[arm]["seconds"] = time.time() - t0; rows[str(sd)] = cur; json.dump(rows, open(out, "w"))
        print(fam, sd, {a: "%.2e" % cur[a]["compute"] for a in arms if a in cur}, flush=True)
    return rows


if __name__ == "__main__":
    fam = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(",")]; out = sys.argv[3]
    arms = sys.argv[4].split(",") if len(sys.argv) > 4 else ["fresh_w", "fixed", "sep_g", "all1", "grp"]
    main(fam, seeds, out, arms, int(sys.argv[5]) if len(sys.argv) > 5 else 1)
