import sys,time,numpy as np
sys.dont_write_bytecode=True
sys.path.insert(0,'/local/home/cmcol/projects/adaptive-intelligence/growing_networks/work/selfpaced')
import sp2
T=sp2.ladder_tasks()
for name,cfg in [('base',{}),('keephist',dict(keephist=True))]:
    rs=[sp2.run_sp(T,s,40,cfg) for s in range(1900,1910)]
    print(name,'work %.2f'%(np.median([r['work'] for r in rs])/1e9),'slips',np.median([r['slips'] for r in rs]),'steps',np.median([r['steps'] for r in rs]),flush=True)
