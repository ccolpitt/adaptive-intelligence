# notes, parts, round 9 (started 19:50 UTC)
- 19:50 read brief, README, ROUND9, ROUND6, pointer/products/squeeze handoffs.
- Code: growing_networks/work/parts/parts.py (the rule + parts), run_main.py, run_layers.py, register.py, chain.sh.
- Pilot seeds 9000-9002 (not registered). Registered seeds 9100-9109. Registered parts001..003 at ~20:00.
- Pilot findings: work score alone picks products on sums and shape-colour (poor held-back); slice score picks gate/adding there. Taking a quarter out of training costs sums a lot (0.49 -> 0.15 for adding only on 6 seeds): the slice has a price in training questions.
- B2 is learned by 4 one-layer products under my criterion (argmax of softmax); B3 is the real two-layer test.
- Main run in the background (chain.sh): results/rows_main.jsonl, rows_layers_main.jsonl.
