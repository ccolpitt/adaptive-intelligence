"""Tables for round seven. Usage: python summarise7.py [out7 dir]. Reads out7/*/exp09?.jsonl and exp100.jsonl."""
import json, sys, glob
from collections import defaultdict
from pathlib import Path
import numpy as np

D = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "out7")


def rows(name):
    R = []
    for f in sorted(glob.glob(str(D / "*" / name))):
        R += [json.loads(l) for l in open(f) if l.strip()]
    return R


def ms(v):
    v = np.array(v, float)
    return f"{100*v.mean():.1f}" + (f" ({100*v.min():.0f}-{100*v.max():.0f})" if len(v) > 1 else "") 


def t096():
    R = rows("exp096.jsonl")
    if not R: return
    print("\n## exp-096 ordered answer (exact % [min-max over runs], within-one %, commonest %, nearest trained %)\n")
    print("| held back | test | arm | runs | exact | within one | commonest | nearest trained | mean answer vs true |")
    print("|---|---|---|---|---|---|---|---|---|")
    G = defaultdict(list)
    for r in R: G[(r["set"], r["test"], r["arm"])].append(r)
    for (s, t, a), L in sorted(G.items()):
        print(f"| {s} | {t} | {a} | {len(L)} | {ms([r['exact'] for r in L])} | {ms([r['within1'] for r in L])} | "
              f"{100*np.mean([r['commonest'] for r in L]):.1f} | {100*np.mean([r['nearest_trained'] for r in L]):.1f} | "
              f"{np.mean([r['mean_answer'] for r in L]):.2f} vs {np.mean([r['mean_true'] for r in L]):.2f} |")


def t097():
    R = rows("exp097.jsonl")
    if not R: return
    print("\n## exp-097 shape and colour (both right % [min-max]; shape right; colour right)\n")
    print("| held-back set | test | arm | runs | both | shape | colour |")
    print("|---|---|---|---|---|---|---|")
    G = defaultdict(list)
    for r in R: G[(r["set"], r["test"], r["arm"])].append(r)
    for (s, t, a), L in sorted(G.items()):
        print(f"| {s} | {t} | {a} | {len(L)} | {ms([r['both'] for r in L])} | {ms([r['shape'] for r in L])} | {ms([r['colour'] for r in L])} |")


def t098():
    R = rows("exp098.jsonl")
    if not R: return
    print("\n## exp-098 two objects (colour of the queried shape, % right [min-max])\n")
    print("| pictures | arm | runs | trained pairs (test A) | never-shown pairs (test B) | training pictures |")
    print("|---|---|---|---|---|---|")
    G = defaultdict(list)
    for r in R: G[(r["n"], r["arm"])].append(r)
    for (n, a), L in sorted(G.items()):
        print(f"| {n} | {a} | {len(L)} | {ms([r['test_A_trained_pairs'] for r in L])} | {ms([r['test_B_held_pairs'] for r in L])} | {ms([r['train_acc'] for r in L])} |")


def t099():
    R = rows("exp099.jsonl")
    if not R: return
    print("\n## exp-099 counting from 300 pictures (exact % [min-max], within one)\n")
    print("| arm | runs | exact | within one | pretraining patch accuracy |")
    print("|---|---|---|---|---|")
    G = defaultdict(list)
    for r in R: G[r["arm"]].append(r)
    for a, L in G.items():
        pa = [r["pretrain_patch_acc"] for r in L if "pretrain_patch_acc" in r]
        print(f"| {a} | {len(L)} | {ms([r['exact'] for r in L])} | {ms([r['within1'] for r in L])} | {ms(pa) if pa else '-'} |")
    seeds = sorted({r["seed"] for r in R})
    print("\nper seed exact:", {a: [round(100 * r["exact"], 1) for r in L] for a, L in G.items()})


def t100():
    R = rows("exp100.jsonl")
    if not R: return
    print("\n## exp-100 shared meaning (H2 retrieval %, H1 retrieval %, accuracy per channel)\n")
    print("| arm | runs | H2 retrieval | H2 retrieval for 3 | H1 retrieval | cos adjacent | cos far (>=3 apart) | cos same | number/lines/dots/digit exact |")
    print("|---|---|---|---|---|---|---|---|---|")
    G = defaultdict(list)
    for r in R: G[r["arm"]].append(r)
    for a, L in G.items():
        h2 = [r["analysis"]["h2"] for r in L]; h1 = [r["analysis"]["h1"] for r in L]
        acc = [np.mean([r["accuracy"][c] for r in L]) for c in ("number", "lines", "dots", "digit")]
        print(f"| {a} | {len(L)} | {ms([x['retrieval'] for x in h2])} | {ms([x['retrieval_for_3'] for x in h2])} | {ms([x['retrieval'] for x in h1])} | "
              f"{np.mean([x['cos_adjacent'] for x in h2]):.2f} | {np.mean([x['cos_far'] for x in h2]):.2f} | {np.mean([x['cos_same'] for x in h2]):.2f} | "
              + "/".join(f"{100*v:.0f}" for v in acc) + " |")
    print("\nper seed H2 retrieval:", {a: [(r["seed"], round(100 * r["analysis"]["h2"]["retrieval"], 1)) for r in L] for a, L in G.items()})


for f in (t096, t097, t098, t099, t100):
    f()


def t101():
    R = rows("exp101.jsonl")
    if not R: return
    print("\n## exp-101 colour-blind shape output (both right % [min-max]; shape; colour)\n")
    print("| held-back set | test | arm | runs | both | shape | colour |")
    print("|---|---|---|---|---|---|---|")
    G = defaultdict(list)
    for r in R: G[(r["set"], r["test"], r["arm"])].append(r)
    for (s, t, a), L in sorted(G.items()):
        print(f"| {s} | {t} | {a} | {len(L)} | {ms([r['both'] for r in L])} | {ms([r['shape'] for r in L])} | {ms([r['colour'] for r in L])} |")


t101()
