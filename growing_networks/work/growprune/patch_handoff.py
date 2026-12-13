p = "/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/growprune/handoff.md"
s = open(p).read()


def rep(a, b, count=1):
    global s
    assert s.count(a) >= 1, a[:60]
    s = s.replace(a, b)


rep(" (There is no `gp06` weight or checkpoint file; there are none anywhere.)", " No weight or checkpoint files were written anywhere.")
rep("testing without training left a surplus neuron on 5 of 12 runs)", "testing without training left a surplus neuron on 3 to 5 of 12 runs)")
rep("| Connections only, weakest first, 300-step test | 6 / 12 / 5 |", "| Connections only, weakest first, 300-step test | 6 / 4 / 5 |")
rep("Without it a surplus neuron survives on 4 to 5 of 12 runs", "Without it a surplus neuron survives on 3 to 5 of 12 runs")
rep("(3) **Connection removal needs no retraining once the neurons are pruned**: with no retraining it reached the smallest connection count on every run of the three tasks that needed it, at 98,338 against 338,797 compute for \"same\".",
    "(3) **Connection removal seems not to need retraining once the neurons are pruned**: in this table the no-retraining arm reached the smallest connection count on all 12 runs of \"a equals b\" (its other two columns are lower only because that arm also skipped retraining for neurons and kept surplus ones), at 98,338 against 338,797 compute for \"same\". The clean test is `gp10` below: retraining for neurons only, none for connections, 108 of 108 at the smallest.")
rep("The cheap policy was 10 to 300 times cheaper in compute", "The cheap policy was 4 to 330 times cheaper in compute")
rep("(for example, 218,854 against 2,808,852 on \"a equals b and c equals d\")", "(218,854 against 2,808,852 on \"a equals b and c equals d\"; 290,496 against 1,179,572 on \"(a and b) or (c and d)\"; 1,386 against 452,586 on \"at least three of four\")")
rep("and only on \"a equals b, c ignored\" did one candidate fail on 2 of 12 runs (4 or more candidates did not).",
    "and only on the two \"one equals another, third ignored\" tasks did one candidate go wrong: it failed to learn \"a equals b\" on 2 of 12 runs and learned \"b equals c\" on all 12 but ended with 6 neurons on 2 of them (4 or more candidates did not).")
rep("(4) The calculator held-back share stays at or below the commonest answer (0.24) in every row, as in round eight.", "(4) The calculator held-back share stays at or near the commonest answer (0.24 on round-eight seeds) in every row, as in round eight; the best row (copies, 0.237) fitted on only 5 of 12 runs.")
rep("(3) The way the new neuron is started moved sums by at most 0.05", "(3) The way the new neuron is started moved sums by about 0.05 at most (0.351 to 0.403)")
rep("| Compute: teaching, median / removal trials, median |", "| Compute on the final network (teaching, plus the accepted removal trials for the removal rows), median / all removal trials spent, median |")
rep("Removing with a test on the newest task alone damages earlier tasks, as predicted: in every run at least one earlier task fell to chance (worst task 0.50).", "Removing with a test on the newest task alone damages earlier tasks, as predicted: no run kept all three, and the worst task averaged 0.50 of its questions right.")
rep("(4) The removal trials cost 17 times the teaching compute (21 million against 1.2 million), and the all-tasks test makes the one-task-at-a-time arm lose its advantage: its total (22 million) is 7 times that of the all-questions-again control without removal.",
    "(4) The removal trials cost 21.2 million compute, against 0.58 million for teaching without removal (36 times) and 2.9 million for the all-questions-again control (7 times); counting teaching plus all trials, the removal-after-each-task arm costs about 22 million, 7.7 times the control, for 13 fewer connections.")
rep("- Unregistered observation: `gp04`'s \"growth by random start with 3 neurons at once\" is not what any arm used; I mention it only as a way growth ends surplus.\n", "- The compute columns in section 7 mix the accepted trials into the final network's counter and also list all trials separately, so they overlap; read them as orders of magnitude.\n")
open(p, "w").write(s)
print("done")
