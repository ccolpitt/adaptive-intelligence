"""Report gr01..gr04: build the arms/measures from results/*.json, call protocol.report, write tables to tables.md."""
import json, os, sys, statistics
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "../../../swarm"))); import protocol
R = lambda n: json.load(open(os.path.join(HERE, "results", n + ".json")))
TK = [("calc", "p"), ("calc", "a"), ("B1", "p"), ("B1", "a"), ("B2", "p"), ("B2", "a")]
KNOWN = {("calc", "a"): 8, ("calc", "p"): 4, ("B1", "a"): 6, ("B1", "p"): 3, ("B2", "a"): 16, ("B2", "p"): 8}
out = []


def med(v):
    v = [x for x in v if x is not None]
    return None if not v else statistics.median(v)


def cell(v, fmt="%.2f"):
    m = med(v); n = sum(x is not None for x in v)
    return "-" if m is None else (fmt % m) + (f" (n={n}/{len(v)})" if n < len(v) else "")


def seeds_of(res, prefix):
    return sorted({int(k.split("|")[-1]) for k in res if k.startswith(prefix + "|")})


def g(d, *ks):
    for k in ks:
        if d is None or not isinstance(d, dict) or k not in d: return None
        d = d[k]
    return d


# ------------------------------------------------------------------ gr01 and gr03
def rep01_03(post=True):
    res = R("gr01")
    arms = {}; arms3 = {}
    sd = sorted({int(k.split("|")[-1]) for k in res if not k.startswith("fixed")})
    tab = ["| Task and neuron kind | Runs that learned (of %d) | Hidden neurons at the end (median) | Smallest known fixed network (hidden) | Connections at the end (median) | Connections of the fixed network of that size (median) | Compute while growing (median) | Compute while removing (median) | Steps to learn (median) |" % len(sd), "|---|---|---|---|---|---|---|---|---|"]
    for task, kind in TK:
        a = f"{task}_{kind}"; rows = [res.get(f"{task}|{kind}|{s}") for s in sd]
        rows = [r for r in rows if r]
        fit = [g(r, "grow", "fit") for r in rows]
        arms[a] = dict(learned=fit, hidden_end=[g(r, "R1", "hidden") for r in rows], conns_end=[g(r, "R1", "conns") for r in rows],
                       grow_cost=[g(r, "grow", "grow_cost") if g(r, "grow", "fit") else None for r in rows], remove_cost=[g(r, "R1", "remove_cost") for r in rows],
                       steps=[g(r, "grow", "fit_step") for r in rows])
        for nm in ("known", "below"):
            fr = [res.get(f"fixed_{nm}|{task}|{kind}|{s}") for s in sd]; fr = [r for r in fr if r]
            if fr:
                arms[f"fixed_{nm}_{a}"] = dict(learned=[g(r, "fixed", "fit") for r in fr], conns_end=[g(r, "fixed", "conns") if g(r, "fixed", "fit") else None for r in fr],
                                               hidden_end=[g(r, "fixed", "hidden") if g(r, "fixed", "fit") else None for r in fr])
        fk = arms.get(f"fixed_known_{a}", {}); fb = arms.get(f"fixed_below_{a}", {})
        tab.append(f"| {task} {kind} | {sum(x or 0 for x in fit)} of {len(fit)} | {cell(arms[a]['hidden_end'], '%.0f')} | {KNOWN[(task, kind)]} (fixed network learned on {sum(x or 0 for x in fk.get('learned', []))} of {len(fk.get('learned', []))}; one smaller: {sum(x or 0 for x in fb.get('learned', []))} of {len(fb.get('learned', []))}) | {cell(arms[a]['conns_end'], '%.0f')} | {cell(fk.get('conns_end', []), '%.0f')} | {cell(arms[a]['grow_cost'], '%.2e')} | {cell(arms[a]['remove_cost'], '%.2e')} | {cell(arms[a]['steps'], '%.0f')} |")
    out.append("### gr01 (smallest network)\n" + "\n".join(tab))
    # gr03
    tab = ["| Task | Removal policy | Runs where it was run | Hidden neurons at end (median) | Connections at end (median) | Compute spent removing (median) | Every training question still right |", "|---|---|---|---|---|---|---|"]
    for task, kind in TK:
        a = f"{task}_{kind}"
        for pol in ("R0", "R1", "R2", "R3"):
            rows = [res.get(f"{task}|{kind}|{s}") for s in sd]; rows = [r for r in rows if r and g(r, "grow", "fit")]
            vals = [g(r, pol) for r in rows if pol in r]
            if not vals: continue
            for m, k in (("remove_cost", "remove_cost"), ("conns_end", "conns"), ("hidden_end", "hidden"), ("right", "right")):
                arms3.setdefault(pol, {}).setdefault(f"{m}:{a}", [v[k] for v in vals])
            tab.append(f"| {a} | {pol} | {len(vals)} | {cell([v['hidden'] for v in vals], '%.0f')} | {cell([v['conns'] for v in vals], '%.0f')} | {cell([v['remove_cost'] for v in vals], '%.2e')} | {sum(v['right'] for v in vals)} of {len(vals)} |")
    out.append("### gr03 (cheaper removal)\n" + "\n".join(tab))
    return arms, arms3


def rep02():
    res = R("gr02"); arms = {}
    tab = ["| Task | Variant | Runs that learned | Steps to learn (median) | Hidden neurons grown (median) | Hidden neurons after removal (median) | Compute growing (median) | Compute removing (median) |", "|---|---|---|---|---|---|---|---|"]
    for task, kind in (("calc", "p"), ("B1", "p"), ("B1", "a")):
        a = f"{task}_{kind}"; sd = sorted({int(k.split("|")[-1]) for k in res})
        for v in ("aligned_1", "random_1", "aligned_3", "random_3"):
            rows = [res.get(f"{v}|{task}|{kind}|{s}") for s in sd]; rows = [r for r in rows if r]
            if not rows: continue
            arms.setdefault(v, {})
            arms[v][f"steps:{a}"] = [g(r, "grow", "fit_step") for r in rows]
            arms[v][f"hidden_end:{a}"] = [g(r, "R1", "hidden") for r in rows]
            arms[v][f"grow_cost:{a}"] = [g(r, "grow", "grow_cost") if g(r, "grow", "fit") else None for r in rows]
            tab.append(f"| {a} | {v} | {sum(g(r, 'grow', 'fit') or 0 for r in rows)} of {len(rows)} | {cell(arms[v][f'steps:{a}'], '%.0f')} | {cell([g(r, 'grow', 'hidden') if g(r, 'grow', 'fit') else None for r in rows], '%.0f')} | {cell(arms[v][f'hidden_end:{a}'], '%.0f')} | {cell(arms[v][f'grow_cost:{a}'], '%.2e')} | {cell([g(r, 'R1', 'remove_cost') for r in rows], '%.2e')} |")
        rows = [res.get(f"orders|{task}|{kind}|{s}") for s in sd]; rows = [r for r in rows if r and g(r, "grow", "fit")]
        for o in ("importance", "creation", "outgoing"):
            if rows:
                arms.setdefault(f"order_{o}", {})[f"hidden_end:{a}"] = [g(r, "N_" + o, "hidden") for r in rows]
                tab.append(f"| {a} | removal order: {o} (from a random-start network grown two at a time, wait 100: median {cell([g(r, 'grow', 'hidden') for r in rows], '%.0f')} neurons) | {len(rows)} grown | - | - | {cell([g(r, 'N_' + o, 'hidden') for r in rows], '%.0f')} | - | {cell([g(r, 'N_' + o, 'remove_cost') for r in rows], '%.2e')} |")
    out.append("### gr02 (choices of O2)\n" + "\n".join(tab))
    return arms


def rep04():
    res = R("gr04"); arms = {}; tab_rows = {}
    variants = ["fixed20", "grow_w200", "grow_w1000", "decay_w200", "decay_w1000", "pull_w200", "pull_w1000", "post_w200"]
    combos = [("sumdiff", "a"), ("compare", "a"), ("calc", "a"), ("calc", "p"), ("B1", "a"), ("B1", "p"), ("B2", "a"), ("B2", "p")]
    sd = sorted({int(k.split("|")[-1]) for k in res})
    hdr = "| Task and kind | Commonest-answer floor | " + " | ".join(variants) + " |"
    t1 = [hdr, "|---|---|" + "---|" * len(variants)]
    t2 = [hdr.replace("Commonest-answer floor", "Runs that learned (all variants shown as learned/6)"), "|---|---|" + "---|" * len(variants)]
    t3 = list(t1[:2])
    for task, kind in combos:
        a = f"{task}_{kind}"; row1 = []; row3 = []; row2 = []; floors = []
        for v in variants:
            rows = [res.get(f"{v}|{task}|{kind}|{s}") for s in sd]; rows = [r for r in rows if r]
            if not rows: row1.append("-"); row3.append("-"); row2.append("-"); continue
            fit = [g(r, "grown", "fit") for r in rows]
            floors += [r.get("floor") for r in rows if r.get("floor") is not None]
            arms.setdefault(v, {})[f"held:{a}"] = [g(r, "grown", "held") if g(r, "grown", "fit") else None for r in rows]
            arms.setdefault(v + "_R1", {})[f"held:{a}"] = [g(r, "R1", "held") for r in rows]
            if v != "fixed20":
                arms.setdefault(v + "_settled", {})[f"held:{a}"] = [g(r, "settled", "held") for r in rows]
            hid = [g(r, "grown", "hidden") if g(r, "grown", "fit") else None for r in rows]
            hid1 = [g(r, "R1", "hidden") for r in rows]; cn = [g(r, "R1", "conns") for r in rows]
            row1.append(cell(arms[v][f"held:{a}"]) + " → " + (cell(arms[v + "_R1"][f"held:{a}"]) if v != "fixed20" else "-"))
            row2.append(f"{sum(x or 0 for x in fit)}/{len(fit)}")
            row3.append(f"{cell(hid, '%.0f')} → {cell(hid1, '%.0f') if v != 'fixed20' else '-'}; conns {cell(cn, '%.0f') if v != 'fixed20' else '-'}")
        arms.setdefault("floor", {})[f"held:{a}"] = floors
        fl = "%.2f" % statistics.median(floors) if floors else "-"
        t1.append(f"| {a} | {fl} | " + " | ".join(row1) + " |")
        t2.append(f"| {a} | - | " + " | ".join(row2) + " |")
        t3.append(f"| {a} | - | " + " | ".join(row3) + " |")
    out.append("### gr04 share of held-back questions right: after growing → after removal (median over runs that learned)\n" + "\n".join(t1))
    out.append("### gr04 runs that learned every training question\n" + "\n".join(t2))
    out.append("### gr04 hidden neurons: grown → removed (median); connections after removal\n" + "\n".join(t3))
    return arms


def rep05():
    res = R("gr05"); arms = {}
    sd = sorted({int(k.split("|")[-1]) for k in res})
    tab = ["| Weight decay and wait | Runs that learned (of %d) | Held-back sums right, after growing (median) | after removal (median) | Hidden neurons after removal (median) | Steps to learn (median) |" % len(sd), "|---|---|---|---|---|---|"]
    for v in ["decay0.01_w1000", "decay0.03_w1000", "decay0.1_w1000", "decay0.03_w3000", "decay0.1_w3000"]:
        rows = [res.get(f"{v}|sumdiff|a|{s}") for s in sd]; rows = [r for r in rows if r]
        if not rows: continue
        arms[v] = {"held:sumdiff_a": [g(r, "grown", "held") if g(r, "grown", "fit") else None for r in rows]}
        arms[v + "_R1"] = {"held:sumdiff_a": [g(r, "R1", "held") for r in rows]}
        tab.append(f"| {v} | {sum(g(r, 'grown', 'fit') or 0 for r in rows)} of {len(rows)} | {cell(arms[v]['held:sumdiff_a'])} | {cell(arms[v + '_R1']['held:sumdiff_a'])} | {cell([g(r, 'R1', 'hidden') for r in rows], '%.0f')} | {cell([g(r, 'grown', 'steps') for r in rows], '%.0f')} |")
    out.append("### gr05 (pushing sums)\n" + "\n".join(tab))
    return arms


def main():
    which = sys.argv[1:] or ["gr01", "gr02", "gr04"]
    do = "--register" in which
    which = [w for w in which if w != "--register"]
    if "gr01" in which:
        a1, a3 = rep01_03()
        if do:
            for id_, arms, note in (("gr01-smallest-on-larger-tasks", a1, "learned = 1 if every training question right within 8,000 steps; hidden_end, conns_end after removal."), ("gr03-cheaper-removal", a3, "see tables.md")):
                o = protocol.report(id_, {"arms": arms}, notes=note, agent="growrules"); print(id_, o["verdict"], json.dumps(o["judge"])[:1500])
    if "gr02" in which:
        a2 = rep02()
        if do:
            o = protocol.report("gr02-which-choices-matter", {"arms": a2}, notes="see tables.md", agent="growrules"); print("gr02", o["verdict"], json.dumps(o["judge"])[:1500])
    if "gr04" in which:
        a4 = rep04()
        if do:
            o = protocol.report("gr04-unseen-questions", {"arms": a4}, notes="see tables.md", agent="growrules"); print("gr04", o["verdict"], json.dumps(o["judge"])[:2500])
    if "gr05" in which:
        a5 = rep05()
        if do:
            o = protocol.report("gr05-pushing-sums", {"arms": a5}, notes="see tables.md", agent="growrules"); print("gr05", o["verdict"], json.dumps(o["judge"])[:1500])
    open(os.path.join(HERE, "tables.md"), "w").write("\n\n".join(out))
    print("\n\n".join(out))


if __name__ == "__main__":
    main()
