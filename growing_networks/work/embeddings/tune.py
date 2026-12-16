"""tune.py: pilot on tuning seeds 13390-13399 only (never reported as results). usage: tune.py '<dict of hp>' seed"""
import sys, os, time; sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, emb
hp = eval(sys.argv[1]); seed = int(sys.argv[2]); tasks, info = emb.build_menu(C.CUR, seed)
t0 = time.time(); L = emb.Learner(tasks, info, seed, dict(d0=8, dmax=8, **hp)); r = L.run(); s = C.summarize(L, r, tasks, info)
print(sys.argv[1], "seed", seed, "ok", s["all_ok"], "H", s["H"], "expo", s["expo_new"], "held+", round(s["held_above_maj"], 3), "slips", s["slips"], "sec", round(time.time() - t0, 1), "parked", s["parked"], flush=True)
