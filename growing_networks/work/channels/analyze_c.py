"""Tables and registered-result dictionaries for ch001, ch002, ch003. Usage: analyze_c.py [report]"""
import sys, json, statistics as st
from pathlib import Path
import numpy as np
RES = Path(__file__).parent / "results"
KIND = {0: "number", 1: "yes-or-no", 2: "action"}


def load(exp):
    p = RES / f"{exp}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def wmean(d, key="acc"):
    n = sum(v["n"] for v in d.values())
    return sum(v[key] * v["n"] for v in d.values() if v[key] is not None) / n if n else None


def measures(r):
    nt = len(r["learned_round"])
    allr = r["tasks_all_right_history"][-1] == nt
    m = dict(all_learned=1.0 if allr else 0.0, rounds_all=r["rounds_run"] if allr else None,
             tasks_ever=sum(v is not None for v in r["learned_round"].values()),
             showings=r["rounds_run"] * r["n_train"])
    if r["arm"] != "onech":
        m["acceptable_share"] = wmean(r["train_final"], "acceptable")
        m["acceptable_share_nowords"] = wmean(r["train_nowords"], "acceptable")
        m["hold_acceptable"] = wmean(r["hold"], "acceptable")
        m["untaught_accept"] = wmean(r["untaught"], "acceptable")
        m["untaught_accept_nowords"] = wmean(r["untaught_nowords"], "acceptable")
        m["untaught_gain"] = m["untaught_accept"] - m["untaught_accept_nowords"]
    if r["arm"] != "onech":
        yn = [t for t in ("sub_check", "stones_win2", "or3") if t in r["untaught"]]
        if yn:
            m["untaught_yn_accept"] = float(np.mean([r["untaught"][t]["acceptable"] for t in yn]))
            m["untaught_yn_right"] = float(np.mean([r["untaught"][t]["acc"] for t in yn]))
    m["hold_acc"] = wmean(r["hold"])
    m["game_hold_acc"] = r["hold"]["ttt"]["acc"]
    m["untaught_right"] = wmean(r["untaught"])
    return m


def collect(exp):
    rows = load(exp)
    arms = {}
    for r in rows:
        if r.get("task") is not None:
            continue
        arms.setdefault(r["arm"], {})[r["seed"]] = measures(r)
    return rows, arms


def lists(arms, order=None):
    out = {}
    for a, byseed in arms.items():
        keys = sorted({k for m in byseed.values() for k in m})
        out[a] = {k: [byseed[s].get(k) for s in sorted(byseed)] for k in keys}
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def table_main(exp, arms_order):
    rows, arms = collect(exp)
    L = lists(arms)
    print(f"\n### {exp}: median over seeds (n seeds in brackets); 'never' = share of runs that did not reach all tasks right at once\n")
    print("| Arm | runs | runs with all 37 tasks right at once | rounds until all right (median of those that did) | share of questions answered on an acceptable channel, taught | same with the instruction words set to zero | held-back accuracy (mean over tasks) | three-in-a-row held-back accuracy | untaught tasks: acceptable channel, with words | without words | untaught tasks: answered right |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for a in arms_order:
        if a not in L: continue
        l = L[a]; n = len(l["all_learned"])
        ra = [x for x in l["rounds_all"] if x is not None]
        print(f"| {a} | {n} | {int(sum(l['all_learned']))} | {fmt(med(ra),0)} | {fmt(med(l.get('acceptable_share', [None])))} | {fmt(med(l.get('acceptable_share_nowords', [None])))} | {fmt(med(l['hold_acc']))} | {fmt(med(l['game_hold_acc']))} | {fmt(med(l.get('untaught_accept', [None])))} | {fmt(med(l.get('untaught_accept_nowords', [None])))} | {fmt(med(l['untaught_right']))} |")
    return rows, arms, L


def per_task(exp, arms_order):
    rows = [r for r in load(exp) if r.get("task") is None]
    tasks = list(rows[0]["learned_round"].keys())
    print(f"\n### {exp}: rounds until each task was first right on every taught question (median over runs; 'x never' = runs in which it never was, by the cap)\n")
    print("| Task | kind | " + " | ".join(arms_order) + " |")
    print("|---|---|" + "---|" * len(arms_order))
    for t in tasks:
        cells = []
        for a in arms_order:
            v = [r["learned_round"][t] for r in rows if r["arm"] == a]
            if not v: cells.append("-"); continue
            nev = sum(x is None for x in v)
            vv = [x for x in v if x is not None]
            cells.append(f"{med(vv):.0f}" + (f" ({nev} never)" if nev else "") if vv else f"never ({nev})")
        k = rows[0]["train_final"][t]["kind"]
        print(f"| {t} | {KIND[k]} | " + " | ".join(cells) + " |")


def channel_table(exp, arm):
    rows = [r for r in load(exp) if r.get("task") is None and r["arm"] == arm]
    print(f"\n### {exp} arm {arm}: channel used per task at the end (share of the task's taught questions, over all {len(rows)} runs pooled)\n")
    print("| Task | kind | number | yes-or-no | action | (fingers) |")
    print("|---|---|---|---|---|---|")
    for t in rows[0]["train_final"]:
        c = np.sum([r["train_final"][t]["chan"] + [0] * (4 - len(r["train_final"][t]["chan"])) for r in rows], 0)
        c = c / c.sum()
        print(f"| {t} | {KIND[rows[0]['train_final'][t]['kind']]} | " + " | ".join(f"{x:.2f}" for x in c) + " |")


def untaught_table(exp, arm):
    rows = [r for r in load(exp) if r.get("task") is None and r["arm"] == arm]
    print(f"\n### {exp} arm {arm}: tasks never taught (pooled over {len(rows)} runs): share of questions answered on an acceptable channel, with the words and with the words zeroed; share right\n")
    print("| Untaught task | kind | acceptable channel, with words | without words | answered right | number / yes-or-no / action chosen, with words |")
    print("|---|---|---|---|---|---|")
    for t in rows[0]["untaught"]:
        a = np.mean([r["untaught"][t]["acceptable"] for r in rows]); b = np.mean([r["untaught_nowords"][t]["acceptable"] for r in rows])
        ri = np.mean([r["untaught"][t]["acc"] for r in rows])
        c = np.sum([r["untaught"][t]["chan"] for r in rows], 0); c = c / c.sum()
        print(f"| {t} | {KIND[rows[0]['untaught'][t]['kind']]} | {a:.2f} | {b:.2f} | {ri:.2f} | " + " / ".join(f"{x:.2f}" for x in c[:3]) + " |")


def ratios():
    rows = load("c4")
    _, c1 = collect("c1")
    c1rows = [r for r in load("c1") if r["arm"] == "right"]
    seeds = sorted({r["seed"] for r in rows})
    out = {}
    for h in (128, 32, 16):
        arm = f"h{h}"
        lc, mr, er, ge = [], [], [], []
        for s in seeds:
            sh = [r for r in c1rows if r["seed"] == s]
            sep = [r for r in rows if r["arm"] == arm and r["seed"] == s]
            if not sh or len(sep) < 37: continue
            sh = sh[0]
            shared_c = sh["rounds_run"] * sh["n_train"] * sh["n_params"] * 6
            sep_c = sum(r["rounds_run"] * r["n_train"] * r["n_params"] * 6 for r in sep)
            sep_p = sum(r["n_params"] for r in sep)
            sep_x = sum(r["rounds_run"] * r["n_train"] for r in sep)
            lc.append(shared_c / sep_c); mr.append(sh["n_params"] / sep_p); er.append(sh["rounds_run"] * sh["n_train"] / sep_x)
            # exposures to learn per question: median over tasks of shared first-right round / separate rounds
            rr = []
            for r in sep:
                t = r["task"]
                a = sh["learned_round"].get(t)
                if a is not None and r["learned_round"][t] is not None:
                    rr.append(a / r["learned_round"][t])
            ge.append(float(np.exp(np.mean(np.log(rr)))) if rr else None)
        out[f"shared_vs_sep{h}"] = dict(learn_ratio=lc, memory_ratio=mr, expo_ratio=er, per_task_rounds_ratio=ge,
                                         sep_never=[sum(1 for r in rows if r["arm"] == arm and r["seed"] == s and r["learned_round"][r["task"]] is None) for s in seeds])
    return out, seeds


def print_ratios():
    out, seeds = ratios()
    print("\n### ch003: shared network (ch001 arm right) against 37 separate networks, one per task (medians over seeds %s)\n" % seeds)
    print("| Separate networks | learning compute ratio (shared / separate, by formula: showings x weights x 6) | memory ratio (weights, shared / separate total) | showings ratio (all questions shown, shared / separate total) | geometric mean over tasks of (rounds until the task is first right in the shared network / rounds in its own network) | separate tasks never learned (cap 3000 rounds) |")
    print("|---|---|---|---|---|---|")
    for k, v in out.items():
        print(f"| {k.replace('shared_vs_sep','width ')} | {fmt(med(v['learn_ratio']))} | {fmt(med(v['memory_ratio']),3)} | {fmt(med(v['expo_ratio']))} | {fmt(med(v['per_task_rounds_ratio']))} | {v['sep_never']} |")
    return out


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "c1"
    if what == "c1":
        table_main("c1", ["right", "form", "full", "fixed", "onech"])
        per_task("c1", ["right", "form", "full", "fixed", "onech"])
        channel_table("c1", "right"); untaught_table("c1", "right"); untaught_table("c1", "full")
    if what == "c2":
        table_main("c2", ["right", "right+f", "form+f"])
        rows = [r for r in load("c2") if r["arm"].endswith("+f")]
        print("\nfinger habit: for tasks whose numbers are all 0 to 10, share of questions answered on number / fingers per run (right+f)\n")
        for r in [r for r in rows if r["arm"] == "right+f"]:
            sub = [t for t in r["train_final"] if r["train_final"][t]["kind"] == 0]
            c = np.sum([r["train_final"][t]["chan"] for t in sub], 0)
            print(r["seed"], "number-kind tasks: number", int(c[0]), "fingers", int(c[3]), "yes-or-no", int(c[1]), "action", int(c[2]),
                  "unlearned:", [t for t, v in r["learned_round"].items() if v is None])
    if what == "c4":
        print_ratios()


def c5_table():
    rows, arms = collect("c5")
    L = lists(arms)
    print("\n### c5: tasks never taught, with and without three taught arithmetic tests (10 runs each, seeds 13410 to 13419)\n")
    print("| Arm | runs with all taught tasks right at once | rounds until all right (median) | untaught yes-or-no tests (a - b equal to c; stones can win; any of three): acceptable channel | same: answered right | all untaught tasks: acceptable channel with words | without words |")
    print("|---|---|---|---|---|---|---|")
    for a in ("base", "checks"):
        l = L[a]
        ra = [x for x in l["rounds_all"] if x is not None]
        print(f"| {a} | {int(sum(l['all_learned']))} of {len(l['all_learned'])} | {fmt(med(ra),0)} | {fmt(med(l['untaught_yn_accept']))} | {fmt(med(l['untaught_yn_right']))} | {fmt(med(l['untaught_accept']))} | {fmt(med(l['untaught_accept_nowords']))} |")
    for a in ("base", "checks"):
        rr = [r for r in rows if r["arm"] == a]
        print(f"\n{a}: per untaught task, acceptable channel share (mean of runs)")
        print(", ".join(f"{t} {np.mean([r['untaught'][t]['acceptable'] for r in rr]):.2f}" for t in rr[0]["untaught"]))


def report_all():
    sys.path.insert(0, str(Path(__file__).parents[3] / "swarm"))
    import protocol
    out = {}
    _, a1 = collect("c1"); out["ch001-three-channels"] = dict(arms=lists(a1))
    _, a2 = collect("c2"); out["ch002-fingers-habit"] = dict(arms=lists(a2))
    _, a5 = collect("c5"); out["ch004-checks-fix-routing"] = dict(arms=lists(a5))
    r4, _ = ratios(); out["ch003-ratios-against-separate"] = dict(arms=r4)
    out["ch005-stuck-replication"] = dict(arms=c67("c6"))
    out["ch006-stuck-on-wrong-channel"] = dict(arms=c67("c7"))
    for k, v in out.items():
        e = protocol.report(k, v, notes="analysis: growing_networks/work/channels/analyze_c.py; tables in the handoff swarm/agents/channels/handoff.md", agent="channels")
        print(k, e["verdict"], json.dumps(e["judge"])[:600])


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "c5":
    c5_table()
if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "report":
    report_all()


def c67(exp):
    rows = load(exp)
    arms = {}
    for r in rows:
        w = [t for t, v in r["train_final"].items() if v["acceptable"] is not None and v["acceptable"] < 0.5]
        m = dict(nsub_learned=0.0 if r["learned_round"].get("n_sub") is None else 1.0, wrong_channel_tasks=float(len(w)),
                 wrong_list=",".join(w), all_learned=1.0 if r["tasks_all_right_history"][-1] == len(r["learned_round"]) else 0.0,
                 rounds_run=r["rounds_run"])
        arms.setdefault(r["arm"], {})[r["seed"]] = m
    return {a: {k: [byseed[s][k] for s in sorted(byseed)] for k in next(iter(byseed.values()))} for a, byseed in arms.items()}


def c67_table(exp):
    L = c67(exp)
    print(f"\n### {exp}: the 11 tasks of finding Q4 (seeds shown in the run list), up to 1500 rounds\n")
    print("| Arm | runs with a whole task answered on a wrong channel | which tasks | runs where a - b was first right on every question | runs with all 11 tasks right at once | median rounds run |")
    print("|---|---|---|---|---|---|")
    for a, l in L.items():
        w = [x for x in l["wrong_list"] if x]
        print(f"| {a} | {sum(1 for x in l['wrong_channel_tasks'] if x > 0)} of {len(l['wrong_channel_tasks'])} | {', '.join(w) or '-'} | {int(sum(l['nsub_learned']))} of {len(l['nsub_learned'])} | {int(sum(l['all_learned']))} of {len(l['all_learned'])} | {st.median(l['rounds_run']):.0f} |")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in ("c6", "c7", "c8") or sys.argv[1].startswith("x"):
    c67_table(sys.argv[1])
