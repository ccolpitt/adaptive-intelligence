import sys, time
sys.dont_write_bytecode = True
import dp, sp
tasks = sp.ladder_tasks()
for name, cfg in [("base", dict(grow=4, win=30)), ("selfwin", dict(grow=4, selfwin=True)), ("selfgrow", dict(grow=4, win=30, selfgrow=True)), ("selfboth", dict(grow=4, selfwin=True, selfgrow=True))]:
    for s in (12190, 12191, 12192):
        t = time.time(); r = dp.full_run(tasks, s, 8, "a", cfg)
        print(name, s, "solved", r["solved"], "nright", r["n_right"], "work %.3g" % r["work"], "Hend", r["H_end"], "growths", r["n_growths"], "slips", r["slips"], "expo", r["expo"], round(time.time() - t, 1), flush=True)
