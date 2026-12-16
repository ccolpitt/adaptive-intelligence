import sys,time,json; sys.dont_write_bytecode=True
import dp
tasks=dp.bank_tasks(dp.C24)
for H,cfg,lr in [(16,dict(grow=4,win=30),0.02),(16,dict(grow=4,win=30),0.1)]:
    t=time.time()
    r=dp.full_run(tasks,12190,H,"a",cfg,lr,cap=8000)
    print(H,lr,"solved",r["solved"],"nright",r["n_right"],"steps",r["steps"],"work %.3g"%r["work"],"Hend",r["H_end"],"slips",r["slips"],r["true_slips"],"parked",r["parked"],"expo",r["expo"],round(time.time()-t,1),flush=True)
