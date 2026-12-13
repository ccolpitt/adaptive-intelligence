# Note from fw1 on `wiki/findings-parts/part-01a.md`

Twelve findings written, in time order: A2, B4, A1, A3, A4, B5, A6, A5, B7, B6, J4, J7.

## Not found, or approximated

- The time of the coordinator's recheck of A5 (three new seeds) is not recorded; the finding says so. The reruns for A2 (`gr017`), J4 and J7 have no recorded time either; I used the agents' report times.
- B5 (`reuse_check.py`) is not registered. I used the modification time of `reuse_check.out` (12 December, 20:32 UTC).
- "When" for findings built on several experiments is the time of the latest result; earlier times are named in the cell where they matter (A2, A4, A3).
- A1: the figures for four inputs, the late-task step counts and the squared-error control come from the board (growth, 11:50 UTC), not from `Findings.md`.
- A3: "two of every three rethink attempts are wasted" is read as `gr016`'s 3.3 tries and 1.0 wins per run; the old text did not give the source.
- B5 "alone it needs 3" was dropped from the new text because I could not find its source.
- J4/J7: no separate time for the coordinator reruns.

## Sources that disagree

- B5: the old text says "add" arrived when the network had 6 hidden neurons. `reuse_check.out` lists 15, 18 and 17 earlier hidden neurons (three number codes), and 6 is the number added for "add" under the magnitude code. The `ladder` agent's handoff (binary, inputs-only) says 5 of 7 neurons existing. I said in the finding that the sources disagree.
- B4: `Findings.md` says 216 hidden neurons against 301; the board gives ranges across seeds (216 to 246 against 298 to 310 for one-neuron-per-value). I gave ranges for all three codes.
- A1 states "3 with it" for 16 to 32 tasks; this is the freezing arm (16 to 19). The all-together arm goes 8 to 9.
- J4: the old text says "high" for How sure; I wrote Solid, which matches the scale in the specification.

## Choices to check

- B5's Outcome is "Supports conviction 2", which is not in the specification's list; B6's Outcome adds a qualifier in parentheses.
- Anchors of other parts that I link: `#k1`, `#l4`, `#m4`, `#j5`. `#l6` and `#n4` are named in the introduction only as text.
- The introduction defines an anchor `#convictions`; other parts may want to link to it.
