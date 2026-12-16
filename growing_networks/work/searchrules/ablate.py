"""Exploratory (not registered): from found rule 1, put each gene that differs from the hand rule back to the hand rule's value, one at a time; seeds 13000-13011 (tuning seeds). Prints median score by set."""
import sys, json, os
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, sr
f1 = json.load(open(os.path.join(HERE, "found.json")))["found1"]; ref = json.load(open(os.path.join(HERE, "ref.json")))
out = {}
diff = [k for k in f1 if f1[k] != sr.HAND[k]]
arms = {"found1": f1, "hand": sr.HAND}
for k in diff: arms["back:" + k] = dict(f1, **{k: sr.HAND[k]})
arms["cap90"] = dict(f1, hmax=90)
for name, g in arms.items():
    row = {}
    for which in ("ladder", "bank"):
        rs = [sr.run(which, s, g) for s in range(13000, 13012)]
        row[which] = dict(score=float(np.median([sr.score(r, ref[which]) for r in rs])), work=float(np.median([r['work1'] + r['work2'] for r in rs])),
                          expo=float(np.median([r['expo1'] + r['expo2'] for r in rs])), D=float(np.median([r['D_share'] for r in rs])), H=float(np.median([r['H_end'] for r in rs])))
    out[name] = row; print(name, {w: {m: round(v, 3) for m, v in d.items()} for w, d in row.items()}, flush=True)
    json.dump(out, open(os.path.join(HERE, "ablate.json"), "w"))
