"""h006: does teaching the first rungs make counting beeps cheaper? Weights left open. Controls: from nothing; rungs with shuffled answers.
   Run: cd growing_networks/work/hearing, then taskset -c 5 ../../../.venv/bin/python h006_ladder_helps.py"""
import numpy as np, time
from common import *
from sounds import *

EID = "h006-ladder-helps-counting"
N_COUNT = 150          # counting clips
STEPS_COUNT = 1500
STEPS_RUNGS = 800
EVERY = 100


def stage1(body, seed, rng, shuffle):
    heads = nn.ModuleList([nn.Sequential(nn.Linear(body.out_dim, 32), nn.ReLU(), nn.Linear(32, 1)) for _ in RUNGS])
    data = []
    for r in RUNGS:
        W, y = rung_data(r, 400, rng)
        if shuffle:
            y = rng.permutation(y)
        data.append((torch.from_numpy(features(W)), torch.from_numpy(y.astype(np.float32))))
    params = list(body.parameters()) + list(heads.parameters())
    opt = torch.optim.Adam(params, lr=3e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=STEPS_RUNGS)
    g = np.random.default_rng(seed)
    body.train()
    for s in range(STEPS_RUNGS):
        loss = 0
        for k, (X, y) in enumerate(data):
            idx = torch.from_numpy(g.choice(len(X), 32, replace=False))
            loss = loss + F.binary_cross_entropy_with_logits(heads[k](body(X[idx])).squeeze(-1), y[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    body.eval()
    accs = []
    for k, r in enumerate(RUNGS):                           # accuracy on fresh clips (true answers; for the shuffled arm this shows nothing was learned)
        W, y = rung_data(r, 500, rng)
        with torch.no_grad():
            accs.append(float(((heads[k](body(torch.from_numpy(features(W)))).squeeze(-1) > 0).numpy() == y).mean()))
    return accs


def main():
    args = cli([10001, 10002, 10003, 10004, 10005, 10006])
    pred = {"all": [
        {"measure": "rung_acc_mean", "arm": "rungs", "is": ">=", "value": 0.9},
        {"measure": "steps_to_85", "arm": "rungs", "is": "<", "than_arm": "shuffled", "times": 0.75},
        {"measure": "exact_final", "arm": "rungs", "is": ">", "than_arm": "shuffled", "times": 1.0}]}
    register(args, dict(id=EID, question="Does teaching the five first hearing rungs make counting beeps (150 training clips) cheaper, beyond what any earlier training does?",
        hypothesis="Round seven found that easier seeing tasks first gave +2 points over scratch and +7 over a shuffled control; the one-network work found about half of an earlier task's saving is a general warm start. So here: after the rungs the counting body reaches 85% exact in at most 0.75 times the steps of the shuffled-answer control, and ends higher. If not, easier tasks first still has not made a harder task cheaper, now in hearing.",
        prediction=pred, arms={"scratch": "counting from random weights", "rungs": "body first taught the five rungs (800 steps, true answers), then counting with every weight open", "shuffled": "same as rungs but each rung's answers shuffled (control for a warm start)"},
        tasks=RUNGS + ["count_beeps"], seeds=args.seeds, budget={"count_clips": N_COUNT, "count_steps": STEPS_COUNT, "rung_steps": STEPS_RUNGS},
        command="cd growing_networks/work/hearing && taskset -c 5 ../../../.venv/bin/python h006_ladder_helps.py"), "h006_ladder_helps.py")
    arms = ["scratch", "rungs", "shuffled"]
    R = {"arms": {a: {"steps_to_85": [], "exact_final": [], "exact_at_300": [], "rung_acc_mean": []} for a in arms}}
    t0 = time.time()
    for seed in args.seeds:
        rng = np.random.default_rng(seed * 23 + 1)
        Xc, cc = count_data(N_COUNT, rng); Xv, cv = count_data(1000, rng)
        for arm in arms:
            setup(seed)
            net = Reader(1)
            r2 = np.random.default_rng(seed * 29 + 5)
            if arm != "scratch":
                ra = stage1(net.body, seed, r2, shuffle=(arm == "shuffled"))
                R["arms"][arm]["rung_acc_mean"].append(float(np.mean(ra)))
            else:
                R["arms"][arm]["rung_acc_mean"].append(float("nan"))
            ev = lambda n: float((np.clip(np.rint(predict(n, Xv).squeeze(-1).numpy()), 0, 9) == cv).mean())
            tr = fit(net, Xc, cc.astype(np.float32), STEPS_COUNT, seed, mse1, evalfn=ev, every=EVERY)
            hit = [s for s, a in tr if a >= 0.85]
            A = R["arms"][arm]
            A["steps_to_85"].append(hit[0] if hit else None); A["exact_final"].append(tr[-1][1])
            A["exact_at_300"].append(dict(tr)[300])
        print(seed, {a: (R["arms"][a]["steps_to_85"][-1], round(R["arms"][a]["exact_final"][-1], 3), round(R["arms"][a]["rung_acc_mean"][-1], 3)) for a in arms}, round(time.time() - t0), flush=True)
    finish(args, EID, R, "steps_to_85 = counting steps (of 1500, evaluated every 100) until exact count right on >=85% of 1000 fresh clips (None = never); the rungs arm also spent 800 steps on rungs first, not counted here; exact_final = after 1500 steps; 150 training clips; 6 runs (10001-10006); the shuffled arm's rung accuracy near 50% shows its answers carried nothing")


main()
