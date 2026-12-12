from r3grow import *
r,net=run_many("freeze_read",2,n_in=5,n_skills=32,dep_frac=0.0)
print([(x['skill'],x['steps'],x['new_nodes']) for x in r['rows'] if x['steps'] is None or x['steps']>400])
print(kept_all(net,*[REP.inputs(boolfun(5,1)),None][:1],None) if False else "")
