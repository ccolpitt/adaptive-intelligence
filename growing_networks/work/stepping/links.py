"""The list of links (parent -> child) for the two-arm test, the unrelated task for arm C, and the chains.  20261216"""
import sys, os, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import st
bank = st.bank
import numpy as np

EXCLUDE = set(st.L_TASKS)
CHAINS = [
    ["count3", "count4", "count5", "count6"],
    ["n_add", "add3", "add4"],
    ["n_max", "max3", "max4"],
    ["and", "and3", "and4"],
    ["or", "or3", "or4"],
    ["n_sub", "abs_diff", "within_one"],
    ["P1", "two_steps", "three_steps"],
    ["B1", "right3", "right4"],
    ["and3", "full_rows", "any_row_full"],
]


def ancestors(n, seen=None):
    seen = set() if seen is None else seen
    for p in bank.builds_on(n):
        if p not in seen and p in bank.REG:
            seen.add(p); ancestors(p, seen)
    return seen


def relation(parent, child):
    """kind of the edge, whether the parent's answer is a step inside the child, and how the inputs line up."""
    sp, pc = bank.get(child), bank.get(parent)
    kind = None
    for e in sp.edges:
        if e.kind == "special": continue
        if parent in e.parents: kind = "builds" if e.kind == "builds" else "compose (parent is an input of the finishing task)"
        if e.finisher == parent: kind = "compose (parent is the finishing task)"
    pf = [(lo, hi) for _, lo, hi in pc.fields]; cf = [(lo, hi) for _, lo, hi in sp.fields]
    if pf == cf: lay = "same inputs"
    elif cf[:len(pf)] == pf: lay = "parent's inputs are the first inputs of the child"
    else: lay = "inputs shown differently"
    return kind, lay


def candidate_links():
    out = []
    for ch in bank.names():
        sp = bank.get(ch)
        if not sp.questions or ch in EXCLUDE or len(sp.questions) < 8: continue
        for p in bank.builds_on(ch):
            if p not in bank.REG or not bank.get(p).questions or p in EXCLUDE or p == ch: continue
            out.append((p, ch))
    return out


def pick_c(parent, child, cal):
    """unrelated task of about the same exposures as the parent: a different skill from both, no builds-on relation to either,
    not one of the later tasks; the closest in log exposures (calibration seeds 12290-12292, median exposures alone)."""
    rel = ancestors(parent) | ancestors(child) | {parent, child}
    sk = {bank.get(parent).skill, bank.get(child).skill}
    ep = max(1.0, float(np.median(cal[parent]["E"]))); best = None
    for n, v in cal.items():
        if n in EXCLUDE or n in rel or bank.get(n).skill in sk or n not in bank.REG: continue
        if parent in ancestors(n) or child in ancestors(n): continue
        if v["width"] > 21 and bank.get(n).skill not in ("Rules of motion",): pass
        e = max(1.0, float(np.median(v["E"])))
        d = abs(np.log(e / ep))
        if best is None or d < best[0] or (d == best[0] and n < best[1]): best = (d, n)
    return best[1]


def build(cal_file=None):
    cal = json.load(open(cal_file or os.path.join(HERE, "cal_all.json")))
    links = []
    for p, ch in candidate_links():
        if p not in cal or ch not in cal: continue
        c = pick_c(p, ch, cal)
        kind, lay = relation(p, ch)
        chain = None
        for cc in CHAINS:
            if ch in cc and cc.index(ch) >= 2 and cc.index(ch) == len(cc) - 1 or (ch in cc and cc.index(ch) >= 2 and cc[cc.index(ch) - 1] == p):
                if ch in cc and cc.index(ch) >= 2 and cc[cc.index(ch) - 1] == p: chain = cc[:cc.index(ch)]
        links.append(dict(parent=p, child=ch, c=c, kind=kind, layout=lay, chain=chain, skill=bank.get(ch).skill, qs=len(bank.get(ch).questions),
                          pskill=bank.get(p).skill, calE_child=float(np.median(cal[ch]["E"])), calE_parent=float(np.median(cal[p]["E"]))))
    return links


if __name__ == "__main__":
    L = build()
    print(len(L), "links;", len({l["skill"] for l in L}), "skills of the child")
    for l in L: print(l["parent"], "->", l["child"], "| C:", l["c"], "|", l["kind"], "|", l["layout"], "| q", l["qs"], "| chain", l["chain"])
