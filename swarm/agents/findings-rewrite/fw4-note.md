# fw4 note: what could not be found, and where sources disagree

Part file: `wiki/findings-parts/part-03.md` (16 findings: C2, C6, C1, C4, C5, C3, C7, C8, C9, J1, J2, J5, K5, L2, M2, N3).

## Could not find
- Coordinator reruns without recorded numbers: finding C1 (STATUS.md says "rechecked"), C2, C6 and C9's later reruns beyond the three seeds quoted. No coordinator experiment record or board line holds them.
- Exact report time of J2 (a coordinator check, not registered). The script and result files were written 13 December 2026, 00:09 to 00:10 UTC; that time is used.
- Time of the coordinator's rerun for J1, K5, L2, M2, N3. The times given are the agents' last registered result or handoff.
- K5 spans a machine restart: results between 02:24 and 15:08 UTC on 13 December. The later time is used.
- The `g000` result time (00:43 UTC, 12 December) is a minute before round one's stated start (00:44).
- Why growing failed in tic-tac-toe (C3): not isolated in any source.

## Sources disagree
- C8: Findings.md calls the first memory design (`l021`) "larger". The handoff and `extnet.memory_network` show it had 3 middle neurons against 6 in the successful `l022`. The text follows the code.
- C9: Findings.md says unprotected networks used "5 or 6" hidden neurons against "13 to 17" for freezing, with accuracy 0.87 to 0.90. `v003_results.json` gives 8 and 22.5 on random tables (accuracy 0.68), 5.5 and 15.5 on the three-skill set (0.86). The figures match the three-skill set only; the text gives the stored ones.
- C6: `l017` prediction (steps within 100 of `t007`) failed on 2 of 5 runs by my calculation; the handoff says only that the bound failed.
- M2: the squeeze handoff says removing connections cut work "3 to 10 times" in one place and "3 to 12" in another; both are stated.
- C1: the finding's "second way found by search" (`s202`) is a faster stall test plus a smaller step, not a change of error measure. The text says so.
- C2: `gr005` evidence (100 of 100) and `gr007` evidence (180 of 180) used different starts for new neurons (lined-up and plain). No experiment combined them. `gr005`'s plain-start comparison (97 of 100) is added from `gr005_results.json`.
- C2: the "smallest known network" is proven for hidden neurons, and for connections only at one hidden neuron (handoff of `tasks`).
