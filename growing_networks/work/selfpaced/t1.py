import sys,time,json
sys.dont_write_bytecode=True
sys.path.insert(0,'/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced')
import sp
T=sp.ladder_tasks()
for name,f in [('sp',lambda: sp.run_sp(T,1900,40)),('fixed_slip',lambda: sp.run_fixed_slip(T,1900,40)),('fixed_all',lambda: sp.run_fixed_all(T,1900,40))]:
    t0=time.time(); r=f(); print(name,r['solved'],r['steps'],'%.3g'%r['work'],r['slips'],round(time.time()-t0,1),'s',r['learned_order'][:16],flush=True)
