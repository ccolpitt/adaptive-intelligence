"""reports.py gs00N  -- build the result dict of one registered experiment from the final rows, write it once (protocol.report), print a table.
reports.py table nested|ladder [rows file]  -- just print the table, write nothing."""
import sys, json, os
sys.dont_write_bytecode = True
sys.path.insert(0, "/local/home/cmcol/projects/adaptive-intelligence/swarm")
import numpy as np
H = os.path.dirname(os.path.abspath(__file__))
med = lambda v: float(np.median(v))


def load(fam, f=None): return json.load(open(f or f"{H}/rows_final_{fam}.json"))


def steps_of(r, task):
    for s in r["stages"]:
        if s["task"] == task: return s["steps"]
    return None


def measures(rows, arm, base="fresh_w"):
    seeds = sorted(rows, key=int); m = dict(ratio_fresh=[], b3_steps=[], b4_steps=[], b2_steps=[], all_right=[], compute=[], neurons=[], memory=[])
    for sd in seeds:
        r = rows[sd]
        if arm not in r: continue
        a = r[arm]; m["ratio_fresh"].append(a["compute"] / r[base]["compute"]); m["compute"].append(a["compute"]); m["all_right"].append(1.0 if a["all_ok"] else 0.0)
        for k, nm in (("b2_steps", "B2"), ("b3_steps", "B3"), ("b4_steps", "B4")): m[k].append(steps_of(a, nm))
        m["neurons"].append(a.get("N")); m["memory"].append(a["memory"])
    return {k: v for k, v in m.items() if v and any(x is not None for x in v)}


def table(rows, arms):
    print(f"{'arm':12} {'right':>6} {'B2':>5} {'B3':>5} {'B4':>5} {'compute':>9} {'x fresh_w':>9} {'range':>13} {'neurons':>8}")
    for a in arms:
        m = measures(rows, a)
        if not m: continue
        f = lambda k: f"{med([v for v in m[k] if v is not None]):5.0f}" if k in m else f"{'-':>5}"
        rr = m["ratio_fresh"]
        print(f"{a:12} {int(sum(m['all_right'])):>3}/{len(rr):<2} {f('b2_steps')} {f('b3_steps')} {f('b4_steps')} {med(m['compute']):9.2e} {med(rr):9.2f} {min(rr):6.2f}-{max(rr):<6.2f} {med([x for x in m.get('neurons', [0]) if x] or [0]):8.0f}")


def paired(rows, a, b):
    r = [rows[s][a]["compute"] / rows[s][b]["compute"] for s in rows if a in rows[s] and b in rows[s]]
    return med(r), min(r), max(r), sum(x < 1 for x in r), len(r)


def conn(n, dc, nout): return n * (dc + 1) + nout * (n + 1)


def bill_split(rows):
    """For all1: per seed, split the bill into: new task trained at the size a separate network would have; extra because the network is bigger; practice on old tasks; tests, warm-up and checks."""
    import run
    tasks = {t["name"]: t for t in run.get_tasks("nested", 4)}
    out = dict(own=[], excess=[], lessons=[], tests=[], share_size_excess_plus_lessons=[], share_b4=[], by_task=[])
    for sd in sorted(rows, key=int):
        a, s = rows[sd]["all1"], rows[sd]["sep_g"]; tot = a["compute"]; own = exc = les = tst = 0; bt = {}
        for st, ss in zip(a["stages"], s["stages"]):
            t = tasks[st["task"]]; dc = int((t["x"].std(0) > 0).sum()); nout = len(t["ycols"]); Cs = conn(ss["n"], dc, nout)
            b = st["bill"]; q = len(t["x"]); alone = st["steps"] * 3 * Cs * q            # this stage's steps, at the size of the task's own separate network
            alone = min(alone, b["train_new"]); own += alone; exc += b["train_new"] - alone; les += b["train_old"]; tst += b["test_new"] + b["test_old"] + b["warm"]
            bt[st["task"]] = st["compute"]
        out["own"].append(own / tot); out["excess"].append(exc / tot); out["lessons"].append(les / tot); out["tests"].append(tst / tot)
        out["share_size_excess_plus_lessons"].append((exc + les) / tot); out["share_b4"].append(bt["B4"] / tot); out["by_task"].append({k: v / tot for k, v in bt.items()})
    return out


def gate_estimate(seeds):
    """Train all1 on the bracket tasks, then switch neurons off one at a time per task (weakest answer weights first), keeping a neuron off if the task is
    still right on every question. Gated cost per question = connections of the kept neurons; compared with the task's own separate network (sep_g)."""
    sys.path.insert(0, H); import final, run, gg
    import torch
    tasks = run.get_tasks("nested", 4); out = dict(need_frac={t["name"]: [] for t in tasks}, gated_over_sep={t["name"]: [] for t in tasks}, need_n={t["name"]: [] for t in tasks}, N=[])
    for sd in seeds:
        r = gg.teach_groups(tasks, sd, final.hp_for("all1"), keep=True); rs = gg.teach_groups(tasks, sd, final.hp_for("sep_g"), keep=True)
        g = r["kept"][0]; net = g["net"]; keys = g["keys"]
        W = torch.cat([b[0].detach() for b in net.blocks]); bb = torch.cat([b[1].detach() for b in net.blocks]); Wo = torch.cat([b[2].detach() for b in net.blocks], 1); bo = net.bo.detach()
        dc = int(net.colmask.sum()); out["N"].append(len(W))
        sepC = {}
        for gs_ in rs["kept"]:
            for t in gs_["tasks"]: sepC[t["name"]] = gs_["net"].C()
        for t in tasks:
            v = gg.view(t, keys); y = v["y"]; idx = v["idx"]
            def ok(mask):
                with torch.no_grad(): o = (torch.tanh(t["x"] @ W[mask].T + bb[mask]) @ Wo[:, mask].T + bo)[:, idx]
                return bool(((o > 0) == (y[:, idx] > 0)).all())
            keep = torch.ones(len(W), dtype=torch.bool); assert ok(keep)
            for k in torch.argsort(Wo.abs().sum(0)).tolist():
                m = keep.clone(); m[k] = False
                if ok(m): keep = m
            n = int(keep.sum()); out["need_n"][t["name"]].append(n); out["need_frac"][t["name"]].append(n / len(W))
            out["gated_over_sep"][t["name"]].append(conn(n, dc, len(idx)) / sepC[t["name"]])
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "table":
        fam = sys.argv[2]; rows = load(fam, sys.argv[3] if len(sys.argv) > 3 else None)
        arms = sorted({a for r in rows.values() for a in r}, key=lambda a: ["fresh_w", "fixed", "sep_g", "all1", "grp"].index(a) if a in ["fresh_w", "fixed", "sep_g", "all1", "grp"] else 9)
        table(rows, arms)
        for a, b in (("fixed", "fresh_w"), ("sep_g", "fresh_w"), ("all1", "fresh_w"), ("all1", "sep_g"), ("grp", "fresh_w"), ("grp", "sep_g")):
            if all(a in r and b in r for r in rows.values()): print(f"paired {a}/{b}: median {paired(rows, a, b)[0]:.2f}, range {paired(rows, a, b)[1]:.2f}-{paired(rows, a, b)[2]:.2f}, below 1 on {paired(rows, a, b)[3]} of {paired(rows, a, b)[4]}")
        sys.exit()
    import protocol
    rows = load("nested"); notes = "Seeds 700-709 (never used for tuning). Medians over seeds; ratios are paired by seed against fresh_w (separate networks grown from small with a warm-up, copyadapt). Details: swarm/agents/growshared/handoff.md."
    if which in ("gs001", "gs002", "gs003"):
        arms = {"gs001": ["fresh_w", "fixed"], "gs002": ["fixed", "sep_g", "all1"], "gs003": ["fresh_w", "sep_g", "grp"]}[which]
        res = {"arms": {a: measures(rows, a) for a in arms}}
        e = protocol.report(f"{which}-" + {"gs001": "both-sides-one-ledger", "gs002": "one-grown-shared-network", "gs003": "groups-with-a-reuse-check"}[which], res, notes=notes, agent="growshared")
        print(e["verdict"], e["judge"])
    if which == "gs004":
        b = bill_split(rows); res = {"arms": {"all1": {k: v for k, v in b.items() if k.startswith("share")}}}
        print({k: (med(v) if k != "by_task" else None) for k, v in b.items()}); print({t: round(med([x[t] for x in b["by_task"]]), 3) for t in b["by_task"][0]})
        e = protocol.report("gs004-where-the-shared-bill-goes", res, notes=notes + " Split: own = the stage's steps at the size of the task's own separate network (sep_g); excess = extra training cost because the network was larger; lessons = practice on old tasks; tests = tests, warm-up (no checks in all1).", agent="growshared"); print(e["verdict"], e["judge"])
    if which == "gs005":
        rows5 = rows; arms = ["all1", "all1_g1", "all1_g4", "all1_half", "sep_g", "sep_g_g1", "sep_g_g4", "sep_g_half"]
        res = {"arms": {a: measures(rows5, a) for a in arms}}
        for a in arms: print(a, "median x fresh_w %.2f" % med(res["arms"][a]["ratio_fresh"]), "right", int(sum(res["arms"][a]["all_right"])), "neurons", med(res["arms"][a]["neurons"]))
        e = protocol.report("gs005-how-fast-to-add-neurons", res, notes=notes, agent="growshared"); print(e["verdict"], e["judge"])
    if which == "gs006":
        lr = load("ladder"); res = {"arms": {a: measures(lr, a) for a in ["fresh_w", "sep_g", "all1", "grp"]}}
        table(lr, ["fresh_w", "sep_g", "all1", "grp"])
        e = protocol.report("gs006-ladder-groups", res, notes=notes.replace("700-709", "700-709 (ladder)"), agent="growshared"); print(e["verdict"], e["judge"])
    if which == "gs007":
        g = gate_estimate(list(range(700, 710)))
        print({k: round(med(v), 3) for k, v in g["need_frac"].items()}, {k: round(med(v), 2) for k, v in g["gated_over_sep"].items()}, "N", med(g["N"]))
        res = {"arms": {"all1": {"need_frac_b3": g["need_frac"]["B3"], "need_frac_b4": g["need_frac"]["B4"], "gated_b4_cost_over_sep": g["gated_over_sep"]["B4"]}}}
        json.dump(g, open(f"{H}/gate_estimate.json", "w"))
        e = protocol.report("gs007-neurons-a-task-needs", res, notes=notes + " Estimate only: neurons switched off without retraining.", agent="growshared"); print(e["verdict"], e["judge"])
    if which in ("gs008", "gs009"):
        fam = "nested" if which == "gs008" else "ladder"; r2 = load(fam, f"{H}/rows_final2_{fam}.json"); arms = ["fresh_w", "sep_g", "all1", "grp"]
        res = {"arms": {a: measures(r2, a) for a in arms}}; table(r2, arms)
        n2 = notes.replace("700-709", "800-809") + " Round-two settings (settings_r2.json): each arm tuned separately on tuning seeds 600-607."
        e = protocol.report("gs008-each-side-tuned-bracket" if which == "gs008" else "gs009-each-side-tuned-ladder", res, notes=n2, agent="growshared"); print(e["verdict"], e["judge"])
