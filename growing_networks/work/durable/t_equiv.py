import sys,time; sys.dont_write_bytecode=True
import dp, sp
tasks=sp.ladder_tasks()
t=time.time(); r0=sp.run_sp(tasks,12190,40); print("sp",r0["work"],r0["slips"],r0["steps"],time.time()-t)
for arm in ["a","b100","c25","d30","e"]:
    t=time.time(); r=dp.full_run(tasks,12190,40,arm); print(arm,r["work"],r["slips"],r["true_slips"],r["steps"],r["solved"],r["n_right"],round(r["share_right"],3),r["expo"],r["reh"],round(time.time()-t,1))
