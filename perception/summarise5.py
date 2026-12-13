"""Tables for round five. Usage: python -m perception.summarise5 DIR   (DIR holds exp075.jsonl ... exp079.jsonl)"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np


def load(p):
    return [json.loads(l) for l in open(p)] if Path(p).exists() else []


def m(x):
    return f"{100 * np.mean(x):.1f}" if len(x) else "-"


def table_find(rows, title):
    print(f"\n## {title}\n")
    sizes = sorted({r["size"] for r in rows})
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    print("| Condition | " + " | ".join(f"{s} pictures (runs)" for s in sizes) + " | corner err px (1000) |")
    print("|---|" + "---|" * (len(sizes) + 1))
    for c in conds:
        cells = []
        for s in sizes:
            v = [r["board"] for r in rows if r["size"] == s and r["condition"] == c]
            cells.append(f"{m(v)}% ({len(v)})" if v else "-")
        e = [r["err_corner_px"] for r in rows if r["size"] == max(sizes) and r["condition"] == c]
        print(f"| {c} | " + " | ".join(cells) + f" | {np.mean(e):.2f} |" if e else f"| {c} | " + " | ".join(cells) + " | - |")
    print("\nChampion score behind the reader (seed 7501 only):")
    for r in rows:
        if "pair_score" in r:
            print(f"- {r['size']} pictures, {r['condition']}: {r['pair_score']:.3f}")


def main(d):
    d = Path(d)
    table_find(load(d / "exp075.jsonl"), "exp-075 locator + reader (whole boards right)")
    r79 = load(d / "exp079.jsonl")
    if r79:
        table_find(r79, "exp-079 with a second look (whole boards right)")
    r76 = load(d / "exp076.jsonl")
    if r76:
        print("\n## exp-076 curriculum\n")
        for r in r76:
            if r["kind"] == "pretrain":
                print("pretrain", r["seed"], r["steps"], {k: round(v, 3) for k, v in r["acc"].items()}, f"{r['secs']:.0f}s")
        by = defaultdict(list); old = defaultdict(list)
        for r in r76:
            if r["kind"] == "board":
                by[(r["size"], r["arm"])].append(r["test_board"])
                if r["patch_acc_after"]:
                    old[(r["size"], r["arm"])].append(r["patch_acc_after"])
        print("\n| Pictures | Arm | whole boards right (mean, runs) | patch tasks at the end (edge, direction, disc, tone) |\n|---|---|---|---|")
        for (s, a), v in sorted(by.items()):
            o = old.get((s, a))
            ot = ", ".join(f"{np.mean([x[t] for x in o]):.3f}" for t in ("edge", "direction", "disc", "tone")) if o else "-"
            print(f"| {s} | {a} | {m(v)}% ({len(v)}) sd {100*np.std(v):.1f} | {ot} |")
    r77 = load(d / "exp077.jsonl")
    if r77:
        print("\n## exp-077 movement (share of pairs with the right column)\n")
        by = defaultdict(list)
        for r in r77:
            by[(r["size"], r["arm"])].append(r["test_acc"])
        for (s, a), v in sorted(by.items()):
            print(f"| {s} pairs | {a} | {m(v)}% ({len(v)}) |")
    r78 = load(d / "exp078.jsonl")
    if r78:
        print("\n## exp-078 digits\n")
        by = defaultdict(list)
        for r in r78:
            if r["kind"] == "digits":
                by[(r["size"], r["arm"])].append(r["test_acc"])
        for (s, a), v in sorted(by.items()):
            print(f"| {s} digit pictures | {a} | {m(v)}% ({len(v)}) |")
        by = defaultdict(list)
        for r in r78:
            if r["kind"] == "pairs":
                by[(r["n_pairs"], r["arm"])].append((r["acc_equal"], r["acc_less"]))
        print("\n| labelled pairs | arm | equal | less than |\n|---|---|---|---|")
        for (n, a), v in sorted(by.items()):
            print(f"| {n} | {a} | {m([x[0] for x in v])}% | {m([x[1] for x in v])}% ({len(v)}) |")
        for r in r78:
            if r["kind"] in ("symbol head", "patch-tasks taught"):
                print(r)


if __name__ == "__main__":
    main(sys.argv[1])
