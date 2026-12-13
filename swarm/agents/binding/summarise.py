"""Tables for the binding handoff. Usage: python summarise.py   (reads out/*/exp*.jsonl, prints markdown + writes tables.md)"""
import glob, json, sys
import numpy as np
from collections import defaultdict
O = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/binding/out"


def load(pat):
    rows = []
    for f in sorted(glob.glob(f"{O}/{pat}")):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def ms(v):
    v = np.asarray(v, float)
    return f"{100*v.mean():.1f} ({100*v.min():.0f} to {100*v.max():.0f})" if len(v) else "-"


out = []
def P(s=""):
    out.append(s); print(s)


def table1(pat, label, keyf, cols):
    rows = load(pat)
    P(f"### {label}  (cells: mean percent, then lowest to highest run; runs = n)")
    P("| arm | n | " + " | ".join(c[0] for c in cols) + " |")
    P("|---|---|" + "---|" * len(cols))
    g = defaultdict(list)
    for r in rows:
        g[keyf(r)].append(r)
    for k in sorted(g):
        rs = g[k]
        n = len({(r["seed"]) for r in rs})
        P(f"| {k} | {n} | " + " | ".join(ms([r[c[1]] for r in rs if c[2](r)]) for c in cols) + " |")
    P()


held = lambda r: r.get("test") == "held"
trn = lambda r: r.get("test") == "trained"
for pat, lab in (("e110*/exp110.jsonl", "exp-110"), ("e112*/exp112.jsonl", "exp-112"), ("e117*/exp117.jsonl", "exp-117")):
    rows = load(pat)
    if not rows:
        continue
    P(f"### {lab}: never-shown pairs and trained pairs, 4 shapes x 4 colours, 4 pairs held back")
    P("| arm | runs | both right, never shown | shape right | colour right | shape answer changes when colour changed | both right, trained pairs |")
    P("|---|---|---|---|---|---|---|")
    for a in sorted({r["arm"] for r in rows}):
        h = [r for r in rows if r["arm"] == a and r["test"] == "held"]; t = [r for r in rows if r["arm"] == a and r["test"] == "trained"]
        P(f"| {a} | {len(h)} | {ms([r['all'] for r in h])} | {ms([r['shape'] for r in h])} | {ms([r['colour'] for r in h])} | {ms([r['shape_flip_on_recolour'] for r in h])} | {ms([r['all'] for r in t])} |")
        gs = [r["reads"]["gates"][0] for r in h if "gates" in r["reads"]]
        if gs:
            P(f"|  gates of the shape output (brightness, R-G, Y-B), mean | | {np.round(np.mean(gs,0),2).tolist()} | | | | |")
    P()

rows = load("e113*/exp113.jsonl")
if rows:
    P("### exp-113: two objects, colour right (percent)")
    P("| arm | runs | trained pairs | both objects never-shown pairs | per run (unseen) |")
    P("|---|---|---|---|---|")
    for a in "CERQ":
        rs = [r for r in rows if r["arm"] == a]
        P(f"| {a} | {len(rs)} | {ms([r['test_A_trained_pairs'] for r in rs])} | {ms([r['test_B_unseen_pairs'] for r in rs])} | {[round(100*r['test_B_unseen_pairs']) for r in rs]} |")
    P()
rows = load("e118*/exp118.jsonl")
if rows:
    P("### exp-118: two objects, per-pixel colour values")
    P("| arm | runs | trained pairs | both objects never-shown pairs | per run (unseen) |")
    P("|---|---|---|---|---|")
    for a in "UVW":
        rs = [r for r in rows if r["arm"] == a]
        P(f"| {a} | {len(rs)} | {ms([r['test_A_trained_pairs'] for r in rs])} | {ms([r['test_B_unseen_pairs'] for r in rs])} | {[round(100*r['test_B_unseen_pairs']) for r in rs]} |")
    P()
rows = load("e114*/exp114.jsonl")
if rows:
    P("### exp-114: pairs shown against both right on never-shown pairs")
    P("| table | pairs shown of total | arm | runs | both right, never shown | shape right | colour right | both right, trained |")
    P("|---|---|---|---|---|---|---|---|")
    for (n, m, ps) in sorted({(r["n"], r["m"], r["pairs_shown"]) for r in rows}, key=lambda x: (x[0], -x[2])):
        for a in "AER":
            h = [r for r in rows if r["n"] == n and r["m"] == m and r["arm"] == a and r["test"] == "held"]
            t = [r for r in rows if r["n"] == n and r["m"] == m and r["arm"] == a and r["test"] == "trained"]
            if h:
                P(f"| {n} by {n} | {ps} of {n*n} | {a} | {len(h)} | {ms([r['all'] for r in h])} | {ms([r['shape'] for r in h])} | {ms([r['colour'] for r in h])} | {ms([r['all'] for r in t])} |")
    P()
rows = load("e116*/exp116.jsonl")
if rows:
    P("### exp-116: size added, 8 of 32 triples never shown")
    P("| arm | runs | all three right, never shown | shape | colour | size | all three, trained triples | train seconds |")
    P("|---|---|---|---|---|---|---|---|")
    for a in "AERT":
        h = [r for r in rows if r["arm"] == a and r["test"] == "held"]; t = [r for r in rows if r["arm"] == a and r["test"] == "trained"]
        if h:
            P(f"| {a} | {len(h)} | {ms([r['all'] for r in h])} | {ms([r['shape'] for r in h])} | {ms([r['colour'] for r in h])} | {ms([r['size'] for r in h])} | {ms([r['all'] for r in t])} | {np.mean([r['train_s'] for r in h]):.0f} |")
    P()
rows = load("e115*/exp115.jsonl")
if rows:
    P("### exp-115: how many of the asked colour (exact count right, percent)")
    P("| arm | runs | trained pairs only: exact / within one | with unseen pairs: exact / within one | commonest answer share (U) |")
    P("|---|---|---|---|---|")
    for a in "XJ":
        rs = [r for r in rows if r["arm"] == a]
        if rs:
            P(f"| {a} | {len(rs)} | {ms([r['exact_C'] for r in rs])} / {ms([r['within1_C'] for r in rs])} | {ms([r['exact_U'] for r in rs])} / {ms([r['within1_U'] for r in rs])} | {ms([r['commonest_U'] for r in rs])} |")
    P()
open("/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/binding/tables.md", "w").write("\n".join(out))
