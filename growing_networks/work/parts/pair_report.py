import json, statistics as st, collections, sys
sys.path.insert(0, "."); import report as rp
rows = [json.loads(l) for l in open("results/rows_pair_main.jsonl")]
a = rp.build(rows)
print(rp.table(a, ["calc", "pointer"], ["full_work_pair", "full_slice_pair"]))
