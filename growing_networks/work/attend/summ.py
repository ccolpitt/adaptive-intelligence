import json, numpy as np
r=json.load(open('at001_results.json'))
for a,d in r['arms'].items():
    c=[x for x in d['compute'] if x]
    print(a,sum(d['mastered']),'/10 med compute %.2e'%np.median(c), 'stored',d['stored'][0],'perq',d['per_question'][0])
r=json.load(open('at002_results.json'))
K=['less','add','sub','next','max']
for a,d in r['arms'].items():
    print(a,sum(d['mastered']),np.mean(d['hidden']).round(1),[round(np.mean(d['hb_'+k]),2) for k in K], round(np.mean(d['hb_all']),2), 'stored',round(np.mean(d['stored'])))
r=json.load(open('at003_results.json'))
print(r['commonest_answer_share'])
for a,d in r['arms'].items():
    zs=[x for x in d['zero_shot'] if x is not None]
    print(a,'zs',round(np.mean(zs),3) if zs else None,'f8',np.median(d['steps_f8']),round(np.mean(d['heldback_f8']),2),'f23',np.median(d['steps_f23']),round(np.mean(d['heldback_f23']),2))
