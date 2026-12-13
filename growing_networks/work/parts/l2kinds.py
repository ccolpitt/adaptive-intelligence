import json, re, collections, statistics as st
for tag in ("main", "check"):
    rows = [json.loads(l) for l in open(f"results/rows_layers_{tag}.jsonl")]
    for arm in ("one_layer", "two_layers", "two_layers_prodonly"):
        c = collections.Counter(); first = collections.Counter(); hid = []
        for r in rows:
            if r["arm"] != arm: continue
            toks = re.findall(r"[apgG]2?", r["parts"])
            for t in toks:
                if t.endswith("2"): c[t[0]] += 1
            if r["fit"]: hid.append(r["hidden"])
            if toks: first[toks[0]] += 1
        print(tag, arm, "layer-2 part kinds", dict(c), "first part", dict(first), "hidden of learned", hid)
