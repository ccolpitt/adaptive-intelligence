# pointer: stock-take after the 13 December restart (written 14:30 UTC)

Done before the restart (earlier agent, 01:57 to 03:25 UTC) and complete for every planned run:
- p001 smallest size per network kind (20 task/value cells, seeds 100-109): results and verdict (refuted) already recorded.
- p004 softmax group (23 cells): results and verdict (supported) already recorded.
- p002 mixed keeps (4 cells x 10 seeds 200-209): complete, no verdict recorded yet.
- p003 growth chooses (2 tasks x 3 rules x 6 seeds 300-305): complete for the 6 seeds the script uses, no verdict yet.
- p006 held-back pairings: k=4 all arms complete (10 seeds); k=8 softmax 10 seeds, k=8 sigmoid only seeds 400-404; no verdict yet.
Registered but never run: p005 (calculator, never started) and p007 (no-penalty control; script finished, not run).
pnet.py checked: imports, gradient check max difference 1.7e-8 (numpy) and 7e-15 (autograd vs formula). Consistent.
Re-queued after restart in chain3.sh: p006 resume, p007, p005; then report p002, p003, p005, p006, p007.
