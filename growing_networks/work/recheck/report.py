"""report.py (20261216, recheck): turn rows_<exp>.json into the measures that were registered, print tables, and (with --write) record the results.
Usage: report.py <k1|l4|k3|e1|c2|m2|all> [--write]"""
import sys, json, os, statistics as st
sys.dont_write_bytecode = True
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol

IDS = dict(k1="rc01-k1-brackets", l4="rc02-l4-ladder", k3="rc03-k3-choosing-order", e1="rc04-e1-going-back-only-to-slipped", c2="rc05-c2-grow-when-stuck", tuned="rc07-k1-l4-separate-side-tuned", tuned1="rc08-k1-l4-both-sides-fixed-size", c2b="rc09-c2-removal-with-longer-retraining", m2="rc06-m2-small-grown-held-back")
HARD = ["same", "different", "same_ab", "parity3"]


def med(v): v = [x for x in v if x is not None]; return st.median(v) if v else float("nan")
def rng(v): v = [x for x in v if x is not None]; return (min(v), max(v)) if v else (float("nan"),) * 2
def fmt(v, d=2): m = med(v); lo, hi = rng(v); return f"{m:.{d}f} ({lo:.{d}f} to {hi:.{d}f})"


def menu_results(rows):
    seeds = sorted(rows, key=int); arms = list(rows[seeds[0]]["arms"]); out = {"arms": {}}
    for a in arms:
        o = {}
        g = lambda s, k: rows[s]["arms"][a][k]
        o["all_right"] = [1.0 if g(s, "all_ok") else 0.0 for s in seeds]; o["n_right"] = [g(s, "n_right") for s in seeds]
        o["ledger_total"] = [g(s, "ledger_total") for s in seeds]; o["seconds"] = [g(s, "seconds") for s in seeds]; o["H"] = [g(s, "H") for s in seeds]
        o["skipped"] = [g(s, "skipped") for s in seeds]; o["slips"] = [g(s, "slips") for s in seeds]; o["shared_n"] = [g(s, "shared_n") for s in seeds]
        o["expo_all"] = [g(s, "expo_all") for s in seeds]; o["params"] = [g(s, "params") for s in seeds]
        if "sep" in rows[seeds[0]]:
            for ref in ("sep", "sep_all"):
                R = lambda s, k: rows[s][ref][k]
                sfx = "" if ref == "sep" else "_all"
                o["ratio_formula_vs_sep" + sfx] = [g(s, "ledger_total") / R(s, "ledger_total") for s in seeds]
                o["ratio_seconds_vs_sep" + sfx] = [g(s, "seconds") / R(s, "seconds") for s in seeds]
                o["ratio_exposures_vs_sep" + sfx] = [g(s, "expo_all") / R(s, "expo_all") for s in seeds]
                o["ratio_memory_vs_sep" + sfx] = [g(s, "params") / R(s, "params") for s in seeds]
        out["arms"][a] = o
    if "sep" in rows[seeds[0]]:
        for ref in ("sep", "sep_all"):
            out["arms"][ref] = dict(ledger_total=[rows[s][ref]["ledger_total"] for s in seeds], seconds=[rows[s][ref]["seconds"] for s in seeds],
                                    all_right=[1.0 if rows[s][ref]["all_ok"] else 0.0 for s in seeds], params=[rows[s][ref]["params"] for s in seeds], H=[rows[s][ref]["H"] for s in seeds])
    return out


def e1_results(rows):
    seeds = sorted(rows, key=int); out = {"arms": {}}
    for a in rows[seeds[0]]["arms"]:
        g = lambda s, k: rows[s]["arms"][a][k]
        out["arms"][a] = dict(share_right=[g(s, "n_right") / 6 for s in seeds], ledger_total=[g(s, "ledger_total") for s in seeds], seconds=[g(s, "seconds") for s in seeds],
                              slips=[g(s, "slips") for s in seeds], parked=[len(g(s, "parked")) for s in seeds], H=[g(s, "H") for s in seeds])
    return out


def c2_smallest(rows):
    seeds = sorted(rows, key=int); tasks = list(rows[seeds[0]]["tasks"]); small = {}
    for t in tasks:
        c = []
        for s in seeds:
            r = rows[s]["tasks"][t]
            if r["grow"]["learned"]: c.append(r["grow"].get("H_pruned", r["grow"]["H"]))
            for k in ("fixed1", "fixed2", "fixed3", "fixed4"):
                if r[k]["learned"]: c.append(r[k]["H"])
        small[t] = min(c) if c else None
    return small


def c2_results(rows):
    seeds = sorted(rows, key=int); tasks = list(rows[seeds[0]]["tasks"]); small = c2_smallest(rows); out = {"arms": {}, "smallest": small}
    for a in ("grow", "fixed1"):
        out["arms"][a] = dict(hard_learned_share=[sum(rows[s]["tasks"][t][a]["learned"] for t in HARD) / len(HARD) for s in seeds],
                              all_learned_share=[sum(rows[s]["tasks"][t][a]["learned"] for t in tasks) / len(tasks) for s in seeds])
    out["arms"]["grow"]["pruned_at_smallest_share"] = [sum(1 for t in tasks if rows[s]["tasks"][t]["grow"]["learned"] and rows[s]["tasks"][t]["grow"]["H_pruned"] == small[t]) / len(tasks) for s in seeds]
    out["arms"]["grow"]["unpruned_at_smallest_share"] = [sum(1 for t in tasks if rows[s]["tasks"][t]["grow"]["learned"] and rows[s]["tasks"][t]["grow"]["H"] == small[t]) / len(tasks) for s in seeds]
    return out


def m2_results(rows):
    seeds = sorted(rows, key=int); out = {"arms": {}}
    arms = [a for a in rows[seeds[0]]["tasks"]["add3"] if isinstance(rows[seeds[0]]["tasks"]["add3"][a], dict)]
    for a in arms:
        o = {}
        for label, tl in (("sums", ["add3", "addsub"]), ("compare", ["n_compare"]), ("calc", ["c_all_ops"])):
            gains = []
            for s in seeds:
                v = []
                for t in tl:
                    r = rows[s]["tasks"][t]
                    if r[a]["fitted"] and r["large20"]["fitted"]: v.append(r[a]["held"] - r["large20"]["held"])
                if v: gains.append(sum(v) / len(v))
            o["gain_" + label] = gains
        out["arms"][a] = o
    return out


def tables(which, rows):
    seeds = sorted(rows, key=int); L = []
    if which in ("k1", "l4"):
        R = menu_results(rows)["arms"]
        L.append(f"| Arm | Every task learned (runs of {len(seeds)}) | Learning compute ratio by formula vs separate (median, range) | Learning compute ratio in seconds vs separate | Same vs separate given all inputs, formula / seconds | Exposure ratio vs separate | Memory ratio vs separate | Hidden neurons |")
        L.append("|---|---|---|---|---|---|---|---|")
        for a, o in R.items():
            if a.startswith("sep"): continue
            L.append(f"| {a} | {int(sum(o['all_right']))} | {fmt(o['ratio_formula_vs_sep'],1)} | {fmt(o['ratio_seconds_vs_sep'])} | {fmt(o['ratio_formula_vs_sep_all'],1)} / {fmt(o['ratio_seconds_vs_sep_all'])} | {fmt(o['ratio_exposures_vs_sep'])} | {fmt(o['ratio_memory_vs_sep'])} | {fmt(o['H'],0)} |")
        for a in ("sep", "sep_all"):
            o = R[a]; L.append(f"| {a} (reference) | {int(sum(o['all_right']))} | {fmt([x/1e6 for x in o['ledger_total']],0)} million multiply-adds | {fmt(o['seconds'])} s | | | {fmt(o['params'],0)} numbers | {fmt(o['H'],0)} |")
        base = R["faithful"]["ratio_seconds_vs_sep"]
        for a in R:
            if a.startswith("sep"): continue
            below = sum(1 for x in R[a]["ratio_seconds_vs_sep"] if x < 1); belowf = sum(1 for x in R[a]["ratio_formula_vs_sep"] if x < 1)
            L.append(f"- {a}: ratio below 1 in seconds on {below} of {len(seeds)} runs, by formula on {belowf}.")
    if which == "k3":
        R = menu_results(rows)["arms"]
        L.append("| Order | Every task learned (runs) | Learning compute by formula, million multiply-adds (median, range) | Seconds | Tasks already right when their turn came | Times an old task was found wrong | Tasks given up |")
        L.append("|---|---|---|---|---|---|---|")
        for a, o in R.items():
            L.append(f"| {a} | {int(sum(o['all_right']))} | {fmt([x/1e6 for x in o['ledger_total']],0)} | {fmt(o['seconds'])} | {fmt(o['skipped'],0)} | {fmt(o['slips'],0)} | {fmt([16-x for x in o['n_right']],0)} |")
        ch = R["chosen"]["ledger_total"]
        for a in ("menu_order", "random_order", "hard_to_easy"):
            r = [c / x for c, x in zip(ch, R[a]["ledger_total"])]; L.append(f"- chosen / {a} by formula: {fmt(r)}; chosen cheaper on {sum(1 for x in r if x<1)} of {len(seeds)} runs. By seconds: {fmt([c/x for c,x in zip(R['chosen']['seconds'],R[a]['seconds'])])}.")
    if which == "e1":
        R = e1_results(rows)["arms"]
        L.append(f"| Schedule | Share of the 6 tasks right at the end (mean, over {len(seeds)} sequences) | Sequences with all 6 right | Learning compute by formula, million multiply-adds (median, range) | Seconds (median) | Old tasks found wrong (median) | Tasks given up (mean) |")
        L.append("|---|---|---|---|---|---|---|")
        for a, o in R.items():
            L.append(f"| {a} | {st.fmean(o['share_right']):.3f} | {sum(1 for x in o['share_right'] if x == 1.0)} | {fmt([x/1e6 for x in o['ledger_total']],1)} | {med(o['seconds']):.2f} | {med(o['slips']):.0f} | {st.fmean(o['parked']):.2f} |")
        a, b = R["slipped_only"], R["practise_everything"]
        L.append(f"- slipped-only / practise-everything compute (median of the per-sequence ratio): {med([x/y for x,y in zip(a['ledger_total'],b['ledger_total'])]):.2f}")
    if which == "c2":
        R = c2_results(rows); sm = R["smallest"]
        L.append(f"| Task | Smallest hidden size any run reached | Grown network learned (runs of {len(seeds)}) | One fixed neuron learned | Fixed 2 / 3 / 4 learned | Grown size before / after removal (median) | Ended at smallest after removal | Training steps spent on removal vs on growing (ratio of formula compute, median) |")
        L.append("|---|---|---|---|---|---|---|---|")
        for t in rows[seeds[0]]["tasks"]:
            g = lambda s, a: rows[s]["tasks"][t][a]
            gl = sum(g(s, "grow")["learned"] for s in seeds); f1 = sum(g(s, "fixed1")["learned"] for s in seeds)
            f = "/".join(str(sum(g(s, f"fixed{k}")["learned"] for s in seeds)) for k in (2, 3, 4))
            hb = [g(s, "grow")["H"] for s in seeds if g(s, "grow")["learned"]]; ha = [g(s, "grow").get("H_pruned") for s in seeds if g(s, "grow")["learned"]]
            at = sum(1 for s in seeds if g(s, "grow")["learned"] and g(s, "grow")["H_pruned"] == sm[t])
            pr = [g(s, "grow")["prune_ledger"] / g(s, "grow")["ledger"] for s in seeds if g(s, "grow")["learned"]]
            L.append(f"| {t} | {sm[t]} | {gl} | {f1} | {f} | {med(hb):.0f} / {med(ha):.0f} | {at} of {gl} | {med(pr):.2f} |")
    if which == "tuned":
        o = tuned_results(rows)["arms"]["faithful"]
        L.append("| Menu | One network of K1's design learned every task (runs of %d) | Tuned separate networks all learned | Learning compute ratio by formula, one network / tuned separate (median, range) | In measured seconds | Runs below 1 by formula / by seconds |" % len(seeds)); L.append("|---|---|---|---|---|---|")
        for m in ("brackets", "ladder"):
            L.append(f"| {m} | {int(sum(o['one_all_learned_'+m]))} | {int(sum(o['sep_all_learned_'+m]))} | {fmt(o['ratio_formula_'+m],1)} | {fmt(o['ratio_seconds_'+m])} | {sum(1 for x in o['ratio_formula_'+m] if x<1)} / {sum(1 for x in o['ratio_seconds_'+m] if x<1)} |")
    if which == "tuned1":
        R = tuned1_results(rows)["arms"]
        L.append("| Menu | Old weights step | One network learned every task (runs of %d) | Fixed size picked (hidden neurons, median) | Learning compute ratio by formula, one network / tuned separate (median, range) | In measured seconds | Runs below 1 by formula / seconds |" % len(seeds)); L.append("|---|---|---|---|---|---|---|")
        for m in ("brackets", "ladder"):
            for a in ("faithful", "open"):
                o = R[a]; L.append(f"| {m} | {a} | {int(sum(o['all_learned_'+m]))} | {med(o['size_'+m]):.0f} | {fmt(o['ratio_formula_'+m])} | {fmt(o['ratio_seconds_'+m])} | {sum(1 for x in o['ratio_formula_'+m] if x<1)} / {sum(1 for x in o['ratio_seconds_'+m] if x<1)} |")
    if which == "c2b":
        old = json.load(open(f"{H}/rows_c2.json"))
        L.append("| Task | Grown network learned (of %d) | Ended at 2 neurons with 300 retraining steps (rc05) | Ended at 2 neurons with 1000 retraining steps | Removal compute / growth compute, 1000 steps (median) |" % len(seeds)); L.append("|---|---|---|---|---|")
        for t in rows[seeds[0]]["tasks"]:
            g = lambda s: rows[s]["tasks"][t]
            L.append(f"| {t} | {sum(g(s)['learned'] for s in seeds)} | {sum(1 for s in seeds if old[s]['tasks'][t]['grow']['learned'] and old[s]['tasks'][t]['grow']['H_pruned']==2)} | {sum(1 for s in seeds if g(s)['learned'] and g(s)['H_pruned']==2)} | {med([g(s)['prune_ledger']/g(s)['ledger'] for s in seeds if g(s)['learned']]):.1f} |")
    if which == "m2":
        for t in ("add3", "addsub", "n_compare", "c_all_ops"):
            arms = [a for a in rows[seeds[0]]["tasks"][t] if isinstance(rows[seeds[0]]["tasks"][t][a], dict)]
            ref = [rows[s]["tasks"][t]["commonest"] for s in seeds]
            L.append(f"**{t}** ({rows[seeds[0]]['tasks'][t]['n_train']} questions trained on, {rows[seeds[0]]['tasks'][t]['n_held']} held back; the commonest training answer is right on {med(ref):.2f} of the held-back questions)")
            L.append(""); L.append("| Network | Runs that fitted every training question (of %d) | Share of held-back questions right, fitted runs only (median, range) | Hidden neurons (median) |" % len(seeds)); L.append("|---|---|---|---|")
            for a in arms:
                f = [rows[s]["tasks"][t][a] for s in seeds if rows[s]["tasks"][t][a]["fitted"]]
                L.append(f"| {a} | {len(f)} | {fmt([x['held'] for x in f])} | {med([x['H'] for x in f]):.0f} |"); 
            L.append("")
    return "\n".join(L)


def tuned_results(rows):
    seeds = sorted(rows, key=int); o = {}
    for m in ("brackets", "ladder"):
        g = lambda s: rows[s]["menus"][m]
        o["ratio_formula_" + m] = [g(s)["one"]["ledger_total"] / g(s)["sep_tuned"]["ledger_total"] for s in seeds]
        o["ratio_seconds_" + m] = [g(s)["one"]["seconds"] / g(s)["sep_tuned"]["seconds"] for s in seeds]
        o["sep_all_learned_" + m] = [1.0 if g(s)["sep_tuned"]["all_ok"] else 0.0 for s in seeds]
        o["one_all_learned_" + m] = [1.0 if g(s)["one"]["all_ok"] else 0.0 for s in seeds]
    return {"arms": {"faithful": o}}


def tuned1_results(rows):
    seeds = sorted(rows, key=int); sep = json.load(open(f"{H}/rows_tuned.json")); out = {"arms": {}}
    for a in ("faithful", "open"):
        o = {}
        for m in ("brackets", "ladder"):
            g = lambda s: rows[s]["menus"][m][a]; sp = lambda s: sep[s]["menus"][m]["sep_tuned"]
            o["ratio_formula_" + m] = [g(s)["ledger_total"] / sp(s)["ledger_total"] for s in seeds]
            o["ratio_seconds_" + m] = [g(s)["seconds"] / sp(s)["seconds"] for s in seeds]
            o["all_learned_" + m] = [1.0 if g(s)["all_ok"] else 0.0 for s in seeds]; o["size_" + m] = [g(s)["H"] for s in seeds]
        out["arms"][a] = o
    return out


def c2b_results(rows):
    seeds = sorted(rows, key=int); tasks = list(rows[seeds[0]]["tasks"]); small = 2
    return {"arms": {"prune1000": dict(pruned_at_smallest_share=[sum(1 for t in tasks if rows[s]["tasks"][t]["learned"] and rows[s]["tasks"][t]["H_pruned"] == small) / len(tasks) for s in seeds])}}


def build(which, rows):
    if which == "c2b": return c2b_results(rows)
    if which == "tuned1": return tuned1_results(rows)
    if which == "tuned": return tuned_results(rows)
    return dict(c2b=c2b_results, tuned1=tuned1_results, tuned=tuned_results, k1=menu_results, l4=menu_results, k3=menu_results, e1=e1_results, c2=c2_results, m2=m2_results)[which](rows)


if __name__ == "__main__":
    which = sys.argv[1]; write = "--write" in sys.argv
    for w in (list(IDS) if which == "all" else [which]):
        p = f"{H}/rows_{w}.json"
        if not os.path.exists(p): print("no rows for", w); continue
        rows = json.load(open(p)); print(f"\n=== {w} ({len(rows)} seeds) ===\n"); print(tables(w, rows))
        res = build(w, rows)
        if write:
            ent = protocol.report(IDS[w], {k: v for k, v in res.items()}, notes=f"tables in swarm/agents/recheck/handoff.md; rows in growing_networks/work/recheck/rows_{w}.json", agent="recheck")
            print("VERDICT", w, ent["verdict"], json.dumps(ent["judge"])[:600])
        else:
            print("judge (not recorded):", json.dumps(protocol.judge(json.loads(json.dumps(protocol.experiments()[IDS[w]]["registered"]["prediction"])), res))[:700])
