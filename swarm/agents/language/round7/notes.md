# notes, language round 7 (started 15:37 UTC, stop by 18:05)
- Code: growing_networks/work/arith_language/ (lang.py core; tune1/tune2 tuning on seeds 7100-7104; lg001..lg005 experiments, seeds 7200-7209).
- One command per script; all `taskset -c 4`, 1 thread. Scripts register then run; `--dry` skips registration.
- 15:50 tuning pass 1: all-kinds net needs >=16 hidden (235 sentences, memorises); best lr was at grid edge (0.1) so tune2 adds 0.3, 1.0.
- A shell command that wrote several files at once was blocked by a safety rule (false positive on a long command); I write files with the file tool.
- 16:20 lg001 (ratio ~5, no decay), lg002 (no help), lg003/4, lg005 done; lg006/007 found weight decay + h=4 masters all kinds and answers held-back add 0.42 -> redo ratio with decay: tune3, lg008.
- 16:55 all done: lg001-lg012 + lg001b registered with verdicts; handoff.md written; nothing running. Step 6 not done.
