"""calibration on seeds 12290-12299 (tuning seeds, NOT used in registered results): exposures of every task alone, and time.
usage: calib.py OUT.json seed_count task1,task2,...|ALL"""
import sys, json, time, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import st, numpy as np, torch
out, ns, names = sys.argv[1], int(sys.argv[2]), sys.argv[3]
if names == "ALL":
    names = [n for n in st.bank.names() if st.bank.get(n).questions and st.bank.get(n).origin == "new" or n in ("copy","not","and","or","same","different","n_add","n_sub","n_mul","n_max","n_compare","n_less","n_equal","n_plus_one","B1","B2","P1","push_speed")]
    names = [n for n in names if st.bank.get(n).questions and len(st.bank.get(n).questions) <= 700]
else: names = names.split(",")
res = json.load(open(out)) if os.path.exists(out) else {}
for n in names:
    if n in res: continue
    t0 = time.time(); rows = []
    for sd in range(12290, 12290 + ns):
        D, sl, S, pr = st.layout([n]); net = st.Net(D, S, sd); t = st.tdata(n)
        r = st.learn(net, torch.tensor(st.padded(n, D)), torch.tensor(t["Y"]), sl[n]); rows.append(r)
    res[n] = dict(q=st.tdata(n)["q"], width=st.tdata(n)["width"], E=[r["E"] for r in rows], ok=[r["ok"] for r in rows], steps=[r["steps"] for r in rows], grown=[r["grown"] for r in rows], sec=time.time() - t0)
    json.dump(res, open(out, "w")); print(n, res[n]["q"], res[n]["steps"], res[n]["ok"], res[n]["grown"], "%.1fs" % res[n]["sec"], flush=True)
