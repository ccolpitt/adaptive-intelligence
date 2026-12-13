p = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/squeeze/handoff.md"
s = open(p).read()
rep = [
 ("| 2 (d = 2) | not fitted / 0.14 plain, 0.21 decay | not fitted / 0.02 / 1.00 |", "| 2 (d = 2) | not fitted (pilot, 5 seeds: 0 to 1 fitted) / 0.14 plain, 0.21 decay | not fitted (pilot) / 0.02 / 1.00 |"),
 ("| 3 | 0.31 (1 of 10) plain, 0.23 decay / 0.22, 0.24 | not fitted / 0.01 / 0.99 |", "| 3 | 0.31 (1 of 10) plain, 0.23 decay / 0.22, 0.24 | not fitted (pilot) / 0.01 / 0.99 |"),
 ("it answers 0.77: one seed in three ended in a state that answered 0.67.", "it answers 0.77 on average over 10 seeds (I did not look at the spread)."),
 ("(sums with decay 6 against 20 neurons: 0.076 against 0.045 in the median;", "(sums with decay, 6 neurons against 20: median 0.076 against the 0.045 needed, which is 1.5 times the 20-neuron median of 0.030;"),
 (" Calculating the \"swapped-pair rule\" at 0.38 to 0.46 means the grown network is about at that rule, not above it by much, on a mix in which the rule covers only the sums.", " The grown network (0.35 to 0.46) is about level with the swapped-pair rule (0.38 to 0.46) on this mix, which covers only the sums, and well below a person's rule (1.00)."),
]
for a, b in rep:
    assert a in s, a[:40]
    s = s.replace(a, b)
open(p, "w").write(s)
print("ok")
