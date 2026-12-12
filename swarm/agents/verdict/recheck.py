import collections, json
from harness.cycle_record import CycleStore
from harness.sanity import recheck
rs = CycleStore('store/cycles').load_all('connect4-L5')
ev = [json.loads(l) for l in open('store/lineages/connect4-L5/events.jsonl')]
ce = [e for e in ev if e.get('kind', e.get('event'))=='contradiction_found' or 'contradiction_found' in json.dumps(e)[:200]]
print("events", len(ce)); print(ce[0])
byc = {}
for e in ce: byc.setdefault(e.get('cycle'), []).append(e)
print("distinct cycles", len(byc), "dups", sum(len(v)>1 for v in byc.values()))
chk = collections.Counter(c for e in ce for c in e.get('checks', []))
print("checks named in events", dict(chk))
# stored sanity per cycle vs recomputed
live = 0; stillhold=0; rows=collections.Counter()
for i, r in enumerate(rs):
    now = {(f.severity,f.check) for f in recheck(r, rs[:i])}
    stored = {(f['severity'],f['check']) for f in (r.sanity or [])}
    if r.cycle in byc:
        sc = {c for c in stored if c[0]=='contradiction'}
        still = sc & now
        rows[(tuple(sorted(c[1] for c in sc)), bool(still))]+=1
        stillhold += bool(still)
    live += any(s=='contradiction' for s,_ in now)
print("cycles with event whose contradiction still holds:", stillhold)
print("by (stored contradiction check, still holds):"); [print(" ",k,v) for k,v in rows.items()]
print("cycles with a contradiction under current checks:", live)
print("events without a contradiction in stored sanity:", [c for c in byc if not any(f['severity']=='contradiction' for f in rs[c].sanity)] if len(rs)>max(byc) else 'n/a')
