"""measures_check.py (emb001): do the two measures of the space score constructed known cases as they should? No network, no learning. Seeds 13300-13399 (one draw each)."""
import sys, os, json; sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, emb
syms = ["true", "false", "on", "off"] + ["n%d" % v for v in range(-6, 13)]
S = len(syms); out = dict(order={}, pair={})
res = {k: [] for k in ["thermometer", "thermometer_noisy", "reversed_thermometer_shuffled_labels", "random"]}
for seed in range(13300, 13400):
    rng = np.random.default_rng(seed); E = rng.normal(size=(S, 8))
    th = np.zeros((S, 18))
    for i, s in enumerate(syms):
        if s.startswith("n"): v = int(s[1:]); th[i] = [1.0 if v > k else 0.0 for k in range(-6, 12)]       # thermometer code of the value
    nums = set(range(0, 8))
    res["thermometer"].append(emb.number_order(th, syms, nums))
    res["thermometer_noisy"].append(emb.number_order(th + rng.normal(size=th.shape) * 0.5, syms, nums))
    sh = th.copy(); idx = [i for i, s in enumerate(syms) if s.startswith("n")]; sh[idx] = sh[rng.permutation(idx)]
    res["reversed_thermometer_shuffled_labels"].append(emb.number_order(sh, syms, nums))
    res["random"].append(emb.number_order(E, syms, nums))
out["order"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), min=float(np.min(v)), max=float(np.max(v))) for k, v in res.items()}
pp = {k: [] for k in ["copies", "slightly_noisy_copies", "random_pair", "opposite_pair"]}
for seed in range(13300, 13400):
    rng = np.random.default_rng(seed); E = rng.normal(size=(S, 8)); pool = list(range(S))
    E2 = E.copy(); E2[2] = E[0]; E2[3] = E[1]                                  # 'on' = copy of 'true', 'off' = copy of 'false'
    pp["copies"].append(emb.pair_percentile(E2, 0, 2, pool))
    E3 = E.copy(); E3[2] = E[0] + rng.normal(size=8) * 0.7; pp["slightly_noisy_copies"].append(emb.pair_percentile(E3, 0, 2, pool))
    pp["random_pair"].append(emb.pair_percentile(E, 0, 2, pool))
    E4 = E.copy(); E4[2] = -E[0]; pp["opposite_pair"].append(emb.pair_percentile(E4, 0, 2, pool))
out["pair"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), min=float(np.min(v)), max=float(np.max(v))) for k, v in pp.items()}
# spread of the pair percentile of a RANDOM pair in a pool of 12 input symbols (what the learned tables are judged against)
pool12 = list(range(12)); v = []
for seed in range(13300, 13400):
    rng = np.random.default_rng(seed); E = rng.normal(size=(S, 8)); v.append(emb.pair_percentile(E, 0, 2, pool12))
out["pair"]["random_pair_pool12"] = dict(mean=float(np.mean(v)), sd=float(np.std(v)), min=float(np.min(v)), max=float(np.max(v)))
out["lists"] = dict(order=res, pair=pp)
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "measures_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
