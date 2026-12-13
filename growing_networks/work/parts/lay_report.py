import json, sys, collections, statistics as st
rows = [json.loads(l) for l in open("results/rows_layers_check.jsonl")]
for arm in ("one_layer", "two_layers", "two_layers_prodonly", "one_layer_prodonly"):
    rs = [r for r in rows if r["arm"] == arm]
    print(arm, "learned", sum(r["fit"] for r in rs), "of", len(rs), "| parts", [r["parts"] for r in rs if r["fit"]][:10], "| hidden med", st.median(r["hidden"] for r in rs), "| conns med of learned", st.median([r["conns"] for r in rs if r["fit"]] or [0]), "| work med", "%.2e" % st.median(r["work"] for r in rs), "| train acc med", round(st.median(r["train"] for r in rs), 3), "| layer2 med", st.median(r["n_layer2"] for r in rs))
