import sys, json
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/growshared")
import final, run, jrun, jg, torch
tasks = run.get_tasks("nested", 4)
for sd in (1000, 1001, 1002):
    hp = jrun.get_hp("jall", "nested")
    r = jg.teach(tasks[:3], sd, dict(hp, thr=0.0), keep=True)
    g = [g for g in r["kept"] if g.tasks[0].name == "B2"][0]
    t = tasks[2]; q = 32; x = t["x"][:q]; y = t["y"][:q][:, t["ycols"]]
    d, keys = jg.donor_of(g, t); pos = [d.keys.index(k) for k in keys]
    with torch.no_grad():
        H = torch.tanh(x @ g.W.T + g.b); Hd = H[:, d.S]
        full = jg.bce(Hd @ d.Wo[pos].T + d.bo[pos], y).item()
        print("seed", sd, "N", g.N, "full copy loss", round(full, 3))
        for rule in ("w", "wstd"):
            sc = d.Wo[pos].abs().sum(0) if rule == "w" else d.Wo[pos].abs().sum(0) * Hd.std(0)
            order = torch.argsort(sc, descending=True).tolist(); res = []
            for m in (8, 16, 24, 32, 40):
                idx = order[:m]
                res.append((m, round(jg.bce(Hd[:, idx] @ d.Wo[pos][:, idx].T + d.bo[pos], y).item(), 3)))
            print("  ", rule, res)
