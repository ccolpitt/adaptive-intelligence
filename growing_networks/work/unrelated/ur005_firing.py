"""ur005: which hidden neurons does each task rely on (switching each off, accuracy drop >= 0.05), overlap between tasks."""
import sys, itertools
from ur import *
seeds = list(range(300, 310)); CASES = [("a_brackets", 4, "easy_hard"), ("c_ops", 4, "easy_hard"), ("b_overlap", 4, "easy_hard")]
out = {}
for fam, n, tag in CASES:
    ts = family(fam, n); byname = {t["name"]: t for t in ts}
    sh = jload(CACHE / f"sh_{fam}_{n}_{tag}.json")
    natural = [t["name"] for t in ts]
    order = natural if fam.startswith("a_") else sorted(natural, key=lambda k: tune_sep(fam, byname[k])["med"] or 1e18)
    tasks = [byname[k] for k in order]; J = []; Jr = []; Js = []; Jrs = []; used = []; shared2 = []; none = []; ok = 0
    for s in seeds:
        r = teach_sequence(tasks, sh["N"], s, lr=sh["lr"], keep_net=True); net = r["net"]; ok += r["all_ok"]
        N = net.N; base = {t["name"]: right(net, t["x"], t["y"]) for t in tasks}; sets = {}
        for t in tasks:
            sets[t["name"]] = set()
        for j in range(N):
            net.mask = torch.ones(N); net.mask[j] = 0
            for t in tasks:
                if base[t["name"]] - right(net, t["x"], t["y"]) >= 0.05: sets[t["name"]].add(j)
        net.mask = torch.ones(N)
        L = [sets[k] for k in order]; used += [len(a) / N for a in L]
        cnt = np.zeros(N)
        for a in L:
            for j in a: cnt[j] += 1
        shared2.append(float((cnt >= 2).mean()))
        Js.append(None); Jrs.append(None); none.append(float((cnt == 0).mean()))
        rng = np.random.default_rng(s); j0 = len(J)
        for a, b in itertools.combinations(range(len(L)), 2):
            u = len(L[a] | L[b]); J.append(len(L[a] & L[b]) / u if u else np.nan)
            ra = set(rng.choice(N, len(L[a]), replace=False)); rb = set(rng.choice(N, len(L[b]), replace=False))
            Jr.append(len(ra & rb) / len(ra | rb) if (ra | rb) else np.nan)
    Js = [float(np.nanmean(J[i*len(list(itertools.combinations(range(len(tasks)),2))):(i+1)*len(list(itertools.combinations(range(len(tasks)),2)))])) for i in range(len(seeds))]
    Jrs = [float(np.nanmean(Jr[i*len(list(itertools.combinations(range(len(tasks)),2))):(i+1)*len(list(itertools.combinations(range(len(tasks)),2)))])) for i in range(len(seeds))]
    out[fam] = dict(js=Js, jrs=Jrs, N=sh["N"], all_ok=ok, share_relied_per_task=float(np.nanmean(used)), jaccard=float(np.nanmean(J)), jaccard_if_random=float(np.nanmean(Jr)),
                    share_neurons_used_by_2plus=float(np.mean(shared2)), share_neurons_used_by_none=float(np.mean(none)))
    print(fam, out[fam], flush=True)
jsave(CACHE / "ur005_summary.json", out)
