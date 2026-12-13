# Note from fw2 (part-01b: the one-network milestone)

File written: `wiki/findings-parts/part-01b.md`, with the sub-heading and ten findings: K1, K4, L4, L5, L6, M4, M6, M7, N2, N4.

## Times

- No result time was recorded for the coordinator's own reruns (K1 audit, K4, L5, L6, M4, M6, M7, N2, N4). I gave the time of the agent's report, taken from `swarm/board.jsonl` (handoff or finding rows): K1 02:55, K4 14:40 (experiments ended about 03:15, before the restart at 03:27), L4 17:33, L5 17:39, L6 17:46, M4 19:36, M6 19:39, M7 19:40, N2 20:51, N4 21:04 UTC, all on 13 December 2026. The `experiments.jsonl` result times are a few minutes earlier (for example 02:54 for K1, 17:08 for L4).
- The wiki commits that added the findings are later still (03:11, 15:00, 17:37, 17:47, 17:50, 19:44, 19:47, 19:47, 20:57, 21:09). I did not use them.
- The coordinator's K1 learning-rate audit has no script I could find (`growing_networks/work/coordinator/` holds only `ladder_ratio.py`, `probe_vs_vector.py`, `reuse_check.py`).

## Places where sources disagree or the old text was unclear

- **K1:** the old text says separate networks cost 3.48 thousand million operations at learning rate 0.03 (coordinator's runs); the agent's handoff gives 3.11e9 at 0.03 for its own runs. I kept the old text's numbers and said they are the coordinator's check.
- **K1:** the old text says "B4 first costs 1.42 times". The handoff says the 1.42 is for the fully reversed order (4, 3, 2, 1). I wrote "reversed order".
- **K4:** the old text gives 5.9 and 4.8 as the cost per question when a silent ReLU neuron is charged for its sum. The handoff table gives 67.4 against 11.0 for separate networks, which is about 6.1 by dividing medians. I kept 5.9 (not checkable from the handoff). The old text gives training compute "about 32 times"; the handoff table gives 32 for final runs and 7.7 with the size search counted, and also says 7.7 for random tables. I gave 7.7 for the three-skill set from the table; it may be a copy of the random-table number.
- **K4:** the old text did not mention the arm "ReLU with the activity penalty and no gate" (10%, 32 hidden neurons; on random tables all tasks kept in 7 of 10 runs). I added it from the handoff, and the wording of the "so what" now says an activity cost is what makes firing sparse.
- **L4:** the handoff names the 20 seeds 8000 to 9009 median 0.84 (17 of 20); the old text pools the coordinator's 20 to make 40 runs, about 0.85, 33 of 40. Consistent. I added the variant "lessons on the two worst tasks at every step: 0.80" from the handoff.
- **L5:** the tuning-seed table (r002) and the test-seed table (r003) give different open-neuron counts (8.5 and 9.15 to 9.2) and different separate sizes (6.75 and 7.52). I used the test seeds.
- **L6:** the old text says lessons were on "the two weakest earlier tasks". The handoff says lessons were on the two most recent earlier tasks for the first ten steps and then only on slipped tasks. I followed the handoff. The old text says the large ratios were tuned on four seeds; the handoff says tuning seeds 100 to 103 and a rule that 3 of 4 must learn.
- **M4:** the sets of 10 runs (A, B, C) have medians 0.83, 0.67 and 0.63 against the adding-only bill, and 0.68 over all 30. The old text calls B and C "agent" runs and gives the coordinator 20 other runs (0.62). I could not tell from the handoff which runs the coordinator's 20 were; I kept the old table.
- **M6:** the old table put 0.83 for "share everything" on nested bracket tasks beside figures counted against the cheaper separate networks. The decide handoff shows 0.83 is against round seven's networks and 1.36 against the networks used in this finding. The old table's "failed on 5 of 5 runs" for the chain is the always-read-everything-with-open-weights learner, not the round-seven learner (which was not run on the chain). I wrote it as in the old table. I added mixed 8 = 54 for share everything from the handoff table.
- **M7:** the old text lists "a smaller learning rate" as a failed recipe; the handoff describes a smaller step on weights in proportion to their importance for old tasks (k = 10 gave 0.92 times, within noise). I used the handoff wording. The handoff also notes that the best recipe charges each task only for its own answer neurons (a counting rule that alone gives 0.66), which the old text left out; I added it.
- **N4:** the old text says the separate networks are "about half the cost" of fixed-size ones. The copyadapt handoff gives 0.63 (B1 to B4). I wrote 0.63. The old text says "measured the old way ... it is still 0.81" as if for B1 to B4; the handoff says 0.81 is for the whole ladder (64 neurons, round eight's count, memory 0.40). I wrote it that way. I added a table row for fixed-size one-hidden-layer separate networks (1.23 in this round's count, 1.36 in round eight's) to explain why the old 0.83 and the new figures differ; round seven's two-layer separate networks cost 1.4 to 1.9 times the one-layer ones (decide handoff).
- **N4:** `ccopy.py` was edited between registered experiments (copyadapt handoff, "How sure"); the headline reproduced on the final code.

## What I could not find

- A recorded time for any coordinator rerun.
- The coordinator's script for the K1 learning-rate audit.
- Which of the M4 runs were the coordinator's twenty.
- A date for the "how sure" claim in L5 that 12 runs were checked: I used the handoff (ten test runs plus the coordinator's two).
