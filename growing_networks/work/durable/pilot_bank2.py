import sys,time; sys.dont_write_bytecode=True
import dp
tasks=dp.bank_tasks(dp.C24)
for arm in "a b25 b100 c25 d10 d30 e".split():
    r=dp.full_run(tasks,12190,16,arm,dict(grow=4,win=30))
    print(arm,"solved",r["solved"],"nright",r["n_right"],"steps",r["steps"],"work %.3g"%r["work"],"Hend",r["H_end"],"slips",r["slips"],r["true_slips"],"expo",r["expo"],flush=True)
r=dp.two_phase(tasks,12190,16,"a",12,dict(grow=4,win=30),arm2="a"); print({k:r[k] for k in ("D_share","R_mean","phase1_ok","phase2_ok","expo1","expo2")})
