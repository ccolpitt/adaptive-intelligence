import json,sys,numpy as np
rows=json.load(open(sys.argv[1])); by={}
for k,r in rows.items(): by.setdefault(r['arm'],[]).append(r)
ref=sys.argv[2] if len(sys.argv)>2 else None
for a,rs in by.items():
    w=[r['work'] for r in rs]; s=[r['slips'] for r in rs]
    print(f"{a:24s} n={len(rs)} solved={sum(r['solved'] for r in rs)} work med {np.median(w)/1e9:.2f}  [{min(w)/1e9:.2f},{max(w)/1e9:.2f}]  slips med {np.median(s):.0f} steps {np.median([r['steps'] for r in rs]):.0f} H_end {np.median([r['H_end'] for r in rs]):.0f}")
