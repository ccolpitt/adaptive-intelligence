"""f002 (uneven task frequencies, a cost on open neurons that grows with a task's frequency) and f003 (a rule inside the learner that notices from a stream
of questions which tasks are asked most and gives them a shorter path). 32 tasks, task frequencies fall off as 1 / rank^1.5 (rank 1 is asked 181 times as
often as rank 32), ranks assigned to tasks at random by the seed.
Usage: f23_uneven_stream.py [--dry] [--seeds ...] [--K 32]; resumable per seed. Writes f23_rows.json (f23_rows_dry.json with --dry)."""
import sys, json, time
from pathlib import Path
import numpy as np
from flib import *
from swarm import protocol

dry = "--dry" in sys.argv
def opt(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
SEEDS = [int(s) for s in opt("--seeds", "12510,12511,12512,12513,12514,12515").split(",")]
K = int(opt("--K", "32"))
ROWS = HERE / ("f23_rows_dry.json" if dry else "f23_rows.json")
LAM = 0.01
CHUNK, NCHUNK, FT_STEPS, FT_LR, CHECK_EVERY = 4096, 8, 300, 0.003, 25   # tuned once on dry seed 12590 after a first dry run lost tasks (lr 0.01, test every 300 steps)


def zipf(K, rng):
    w = 1.0 / np.arange(1, K + 1) ** 1.5
    w = w / w.sum()
    p = np.empty(K); p[rng.permutation(K)] = w
    return p


def summarize(net, S, p, kept_info=None):
    m = measure(net, S["Y"], S["C"])
    loop, setup = costs(net, m["nopen"])
    top = np.argsort(-p)[:5]; bottom = np.argsort(p)[:16]
    return dict(kept=m["kept"], all_right=int(m["kept"] == len(p)), loop_cost=expected(loop, p), batch_cost=expected(loop + setup / 256, p),
                single_cost=expected(loop + setup, p), loop_cost_equal=float(loop.mean()), open_top5=float(m["nopen"][top].mean()),
                open_bottom16=float(m["nopen"][bottom].mean()), open_mean=float(m["nopen"].mean()), used=m["used"], nopen=m["nopen"].tolist())


def run_uneven(S, p, s):
    out = {}
    base = None
    for arm, alpha in (("uniform", 0.0), ("sqrt", 0.5), ("prop", 1.0)):
        net = ENet(128, 16, s * 31 + 7)
        r = train(net, S["Y"], S["C"], lam_vector(p, LAM, alpha), p=p, max_steps=8000)
        d = summarize(net, S, p)
        fr = r["first_right"]
        d.update(steps=r["steps"], train_compute=r["compute"], exposures_median=float(np.median(fr[fr > 0])) if (fr > 0).any() else None,
                 exposures_max=int(fr.max()) if (fr > 0).all() else None)
        out[arm] = d
        if arm == "uniform":
            base = net.state()
    return out, base


def stream_phase(net, S, p, rng, automate):
    """a stream of NCHUNK x CHUNK questions, each question's task drawn with frequency p and its question uniformly among the 256.
    The learner keeps a count per task (rule state). After each chunk it works out p_hat = (count+1)/(asked+K), tests every task on all 256 questions
    (compute counted; any task wrong on some question is 'slipped' and its 256 questions join the next fine-tune), and takes FT_STEPS gradient steps on the
    chunk's questions (+ slipped tasks) with a cost on open gates of lam0*(K*p_hat)^1 (automate) or lam0 (control: the same steps, no frequency)."""
    Y, C = S["Y"], S["C"]
    Kt = len(p)
    counts = np.zeros(Kt)
    opt_ = torch.optim.Adam(net.params, lr=FT_LR)
    log = []
    exposures = 0
    compute = 0.0
    min_kept = Kt
    slipped = np.zeros(Kt, bool)
    for ch in range(NCHUNK):
        tasks = rng.choice(Kt, CHUNK, p=p); qs = rng.integers(0, Q, CHUNK)
        counts += np.bincount(tasks, minlength=Kt)
        W = torch.zeros(Kt, Q)
        W[tasks, qs] = 1.0
        if slipped.any():
            W[torch.as_tensor(np.where(slipped)[0])] = 1.0
        n_rows = int(W.sum())
        phat = (counts + 1) / (counts.sum() + Kt)
        lam = lam_vector(phat, LAM, 1.0) if automate else lam_vector(phat, LAM, 0.0)
        lam_t = torch.as_tensor(lam).float()
        base_W = W.clone()
        for it in range(FT_STEPS):
            if it % CHECK_EVERY == 0 and it > 0:       # the learner's own full test; a task wrong on some question is re-taught in full
                mm = measure(net, Y, C)
                compute += float(sum(net.setup_cost(int(o)) for o in mm["nopen"])) + float(((mm["nopen"] * (N_IN + 1) + 1).sum()) * Q)
                W = base_W.clone()
                if (~mm["right"]).any():
                    W[torch.as_tensor(np.where(~mm["right"])[0])] = 1.0
                n_rows = int(W.sum())
            exposures += n_rows
            z, L, sig, _a = net.forward(C)
            nopen = (L.detach() > 0).sum(1).float()
            compute += 3 * (float((nopen * (N_IN + 1) + 1).sum()) * Q + float(sum(net.setup_cost(int(o)) for o in nopen))) * (n_rows / (Kt * Q))
            ok = ((z.detach() > 0) == (Y > 0)).float()
            seen = W.sum(1)
            right_seen = ((ok * W).sum(1) == seen) & (seen >= 8)             # judged right only on the questions it was shown, and only if shown at least 8
            ls = torch.nn.functional.softplus(-Y * z)
            loss = (ls * W).sum() / n_rows + (lam_t * sig.sum(1) * right_seen.float()).mean()
            opt_.zero_grad(); loss.backward(); opt_.step()
        for _rep in range(200):                                             # going back: re-teach slipped tasks (all 256 questions, no cost on gates) until none is wrong
            mm = measure(net, Y, C)
            compute += float(sum(net.setup_cost(int(o)) for o in mm["nopen"])) + float(((mm["nopen"] * (N_IN + 1) + 1).sum()) * Q)
            if mm["right"].all():
                break
            W = torch.zeros(Kt, Q); W[torch.as_tensor(np.where(~mm["right"])[0])] = 1.0
            n_rows = int(W.sum()); exposures += n_rows
            z, L, sig, _a = net.forward(C)
            nopen = (L.detach() > 0).sum(1).float()
            compute += 3 * (float((nopen * (N_IN + 1) + 1).sum()) * Q + float(sum(net.setup_cost(int(o)) for o in nopen))) * (n_rows / (Kt * Q))
            loss = (torch.nn.functional.softplus(-Y * z) * W).sum() / n_rows
            opt_.zero_grad(); loss.backward(); opt_.step()
        m = measure(net, Y, C)                                              # the learner's own full test of every task
        compute += float(sum(net.setup_cost(int(o)) for o in m["nopen"])) + float(((m["nopen"] * (N_IN + 1) + 1).sum()) * Q)
        slipped = ~m["right"]
        min_kept = min(min_kept, m["kept"])
        loop, setup = costs(net, m["nopen"])
        log.append(dict(chunk=ch + 1, kept=m["kept"], loop_cost=expected(loop, p), n_rows=n_rows))
    return dict(log=log, exposures=exposures, compute=compute, min_kept=min_kept, phat=phat.tolist())


def main():
    rows = json.load(open(ROWS)) if ROWS.exists() else []
    done = {r["seed"] for r in rows}
    T = make_pool()
    for s in SEEDS:
        if s in done:
            continue
        t0 = time.time()
        rng = np.random.default_rng(s)
        idx = draw(T, K, s)
        S = subset(T, idx)
        p = zipf(K, rng)
        unev, base = run_uneven(S, p, s)
        out = dict(seed=s, K=K, p=p.tolist(), tasks=S["names"], uneven=unev, stream={})
        for arm, auto in (("auto", True), ("control", False)):
            net = ENet(128, 16, s * 31 + 7); net.load(base)
            start = summarize(net, S, p)
            st = stream_phase(net, S, p, np.random.default_rng(s + 1), auto)
            end = summarize(net, S, p)
            top = np.argsort(-p)[:5]
            end["phat_top5_rank_agree"] = int(len(set(np.argsort(-np.array(st["phat"]))[:5]) & set(top)))
            out["stream"][arm] = dict(start=start, end=end, **st)
        out["secs"] = time.time() - t0
        rows.append(out)
        json.dump(rows, open(ROWS, "w"))
        u = unev
        print(s, int(out["secs"]), "uneven loop cost", {a: round(u[a]["loop_cost"], 1) for a in u}, "kept", {a: u[a]["kept"] for a in u},
              "stream", {a: (round(out["stream"][a]["start"]["loop_cost"], 1), round(out["stream"][a]["end"]["loop_cost"], 1), out["stream"][a]["end"]["kept"],
                             out["stream"][a]["min_kept"]) for a in out["stream"]}, flush=True)
    # ------------------------------------------------------------------ results
    R = [r for r in rows if r["seed"] in SEEDS]
    res2 = {"arms": {a: {k: [r["uneven"][a][k] for r in R] for k in ("kept", "all_right", "loop_cost", "batch_cost", "single_cost", "loop_cost_equal", "open_top5", "open_bottom16", "exposures_median", "train_compute")}
                      for a in ("uniform", "sqrt", "prop")}}
    res3 = {"arms": {}}
    for a in ("auto", "control"):
        res3["arms"][a] = {"start_loop_cost": [r["stream"][a]["start"]["loop_cost"] for r in R], "end_loop_cost": [r["stream"][a]["end"]["loop_cost"] for r in R],
                           "end_kept": [r["stream"][a]["end"]["kept"] for r in R], "min_kept": [r["stream"][a]["min_kept"] for r in R],
                           "end_all_right": [r["stream"][a]["end"]["all_right"] for r in R], "exposures": [r["stream"][a]["exposures"] for r in R],
                           "end_open_top5": [r["stream"][a]["end"]["open_top5"] for r in R], "end_open_bottom16": [r["stream"][a]["end"]["open_bottom16"] for r in R],
                           "end_over_start": [r["stream"][a]["end"]["loop_cost"] / r["stream"][a]["start"]["loop_cost"] for r in R],
                           "end_batch_cost": [r["stream"][a]["end"]["batch_cost"] for r in R], "end_single_cost": [r["stream"][a]["end"]["single_cost"] for r in R]}
    json.dump(dict(f002=res2, f003=res3), open(HERE / ("f23_results_dry.json" if dry else "f23_results.json"), "w"))
    if not dry:
        for eid, res, pf in (("f002-uneven-frequencies", res2, "f002_prediction.json"), ("f003-automate-with-experience", res3, "f003_prediction.json")):
            j = protocol.judge(json.load(open(HERE / pf)), res)
            print(eid, j["verdict"], json.dumps(j["parts"]))
            protocol.report(eid, res, notes="Rows: growing_networks/work/frequency/f23_rows.json")


main()
