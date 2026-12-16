import sys, json
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/exposures")
import lib
H = json.load(open("/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/taskbank/measure_results.json"))
for name in ["same", "n_less", "count5", "n_add"]:
    h = H[name]["smallest_hidden"]
    for cfg in [dict(method="adam"), dict(method="adam", lr=0.3), dict(method="gdls"), dict(method="lbfgs"),
                dict(method="lm", loss="mse"), dict(method="lm", loss="hinge"), dict(method="adam", init="lined"),
                dict(method="adam", only_wrong=True)]:
        r = lib.learn(name, h, 12999, **cfg)
        print(name, h, cfg, r["ok"], round(r["showings"], 1), r["exp"], r["exp_incl_checks"], "%.1e" % r["flops"], round(r["secs"], 2))
