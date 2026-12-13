import time, l16
for t in l16.ORDER:
    for L in (1,2):
        t0=time.time(); r=l16.fit_alone(t,32,0,layers=L,lr=0.03)
        print(t,L,r['ok'],r['steps'],'%.2e'%r['work'],round(time.time()-t0,1),flush=True)
t0=time.time(); r=l16.fit_sequence(l16.ORDER,48,0)
print(r['ok'],'%.2e'%r['work'],r['steps'],round(time.time()-t0,1),[(s['task'],s['steps']) for s in r['stages']])
