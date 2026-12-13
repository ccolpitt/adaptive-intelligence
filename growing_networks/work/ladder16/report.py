import sys, statistics as st
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import protocol
import analyze as A
S = A.SEEDS
A.summary()
sh = A.shared
bt = [A.bill("sep_tuned", s) for s in S]; bf = [A.bill("sep_fixed", s) for s in S]
res1 = {"arms": {"tuned": {"work": bt}, "fixed_40_1layer": {"work": bf}}}
def arm(a):
    d = sh[a]
    return {"ratio": [d[s]["work"] / A.bill("sep_tuned", s) for s in S], "below_1": [float(d[s]["work"] < A.bill("sep_tuned", s)) for s in S],
            "all_right": [float(d[s]["ok"]) for s in S], "work": [d[s]["work"] for s in S]}
res2 = {"arms": {"separate": {"work": bt, "all_right": [float(A.sep_ok("sep_tuned", s)) for s in S]}, "shared": arm("shared"), "shared_2layer": arm("shared_2layer")}}
res3 = {"arms": {"shared": arm("shared"), "one_layer": arm("shared"), "lessons_every_step": arm("every"), "random_order": arm("random"),
                 "smaller_half": arm("smaller_half"), "two_layers": arm("shared_2layer"), "private_answer_groups": arm("privhead")}}
notes = {
 "l16-001-separate-bill-tuned": "Tuned = cheapest setting that learned all 3 tuning runs and 20 validation seeds (7200-7219), grid extended to rate 0.3 because the best rate was at the 0.1 edge; for tasks other than B2-B4 sizes below 8 or rate 0.3 were excluded because they failed on some evaluation seeds. Medians: tuned %.3g, fixed %.3g." % (st.median(bt), st.median(bf)),
 "l16-002-ladder-ratio": "Registered text said the shared arm has two hidden layers; tuning showed one hidden layer 2.3 times cheaper, so the headline 'shared' arm is one hidden layer (64 neurons, rate 0.1) and the two-layer network is arm shared_2layer (ratio %.2f). B1 to B4 share one answer group (as in the milestone learner)." % st.median(res2["arms"]["shared_2layer"]["ratio"]),
 "l16-003-which-part-matters": "The registered 'one_layer' arm is the headline arm (identical, so its prediction fails by construction); the ablation that matters is two_layers. Private answer groups per bracket task (privhead) is an extra ablation.",
}
for i, r in [("l16-001-separate-bill-tuned", res1), ("l16-002-ladder-ratio", res2), ("l16-003-which-part-matters", res3)]:
    e = protocol.report(i, r, notes=notes[i], agent="ladder16")
    print(i, e["verdict"])
# memory
d = sh["shared"]
mem_sh = st.median(d[s]["mem"] for s in S); peak_sh = st.median(d[s]["peak"] for s in S)
mem_sep = st.median(sum(A.sep["sep_tuned"][s][t]["mem"] for t in A.l16.ORDER) for s in S)
peak_sep = st.median(max(A.sep["sep_tuned"][s][t]["peak"] for t in A.l16.ORDER) for s in S)
print("memory stored: shared %d, separate (all 16) %d; peak during training: shared %d, separate largest %d" % (mem_sh, mem_sep, peak_sh, peak_sep))
