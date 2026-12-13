import json, subprocess
D='growing_networks/work/sparse/'
for f in ('sp001','sp002','sp003'):
    print('-----', f)
    print(''.join(open(D+f+'.log').readlines()[-12:]))
for l in open('growing_networks/records/experiments.jsonl'):
    r = json.loads(l)
    if r.get('agent') == 'sparse':
        print('\n###', r.get('id'), r.get('verdict'), list(r))
        for k in ('hypothesis', 'prediction', 'predictions', 'notes', 'command'):
            if k in r:
                print(k, ':', str(r[k])[:1800])
        if 'judge' in r:
            print(json.dumps(r['judge'])[:1500])
