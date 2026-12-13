# Reading, copyadapt (round nine)

I read project material only, and checked each against the file itself, not from memory.

| Source | What it claims | Checked how | What it suggested |
|---|---|---|---|
| `swarm/ROUND9.md`, `swarm/README.md` | Defaults: separate networks get every trick; a choosing rule is charged for choosing; one core; register before running. | Read the files. | Baseline = `fresh_w` (warm-up and growth); charge the probe and the switching-off test. |
| `swarm/agents/decide/handoff.md` and `growing_networks/work/decide/dl.py` | Frozen reading of old neurons: 0.18 times separate on a chain, 1.2 to 3 times on unrelated tasks; freezing beats lessons everywhere. | Read the handoff and the code; reproduced its numbers on my seeds (`frozen`, `fresh_w`, `shared` rows). | I copied `dl.py` to `cdl.py` (two additions: a column mask per block, mask-aware ledger) and built the copy arm on its blocks and ledger. |
| `swarm/agents/scaling/handoff.md` | Open weights fail on unrelated tasks because old tasks slip; the best recipe cuts 57 times to 13 times. | Read. | Reason to expect a copy arm to stay flat on unrelated tasks (nothing is disturbed). It did not stay flat, for a different reason (see handoff). |
| `swarm/agents/deepladder/handoff.md`, `growing_networks/work/deepladder/dl.py`, `chosen.json` | On the ladder one open network is 0.95 of products-allowed separate networks and 0.68 of adding-only separate networks; saving is all B3. | Read; re-ran its open-weights arm (`shared_l1`) and its tuned separate networks on seeds 300-309 (`ladder_ref.py`). | The reference for the 0.65 figure, in its own ledger. |
| `wiki/Findings.md` K1, M4, M6, M7 | See the handoffs above. | Read the four entries. | None new. |
