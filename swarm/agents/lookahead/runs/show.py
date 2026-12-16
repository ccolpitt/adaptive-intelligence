import json,sys
R="/local/home/cmcol/projects/adaptive-intelligence/swarm/agents/lookahead/runs"
for f in ("exp152","exp154"):
    try:
        for l in open(f"{R}/{f}.jsonl"):
            r=json.loads(l); print(f,r['ch'],r['N_champ'],r['seed'],'wm',r['wm'],r['train_seconds'],'champ',round(r['held_champ']['top1'],3),'rand',round(r['held_rand']['top1'],3),'vsC8',round(r['vs_C8']['share'],3),'vsC12',round(r['vs_C12']['share'],3))
    except FileNotFoundError: pass
try:
    for l in open(f"{R}/exp153.jsonl"):
        r=json.loads(l); print('153',r['seed'],r['tag'],r.get('elapsed'),r.get('train_positions'),'champ',round(r['held_champ']['top1'],3),'rand',round(r['held_rand']['top1'],3),{k:round(r[k]['share'],3) for k in ('vs_C6','vs_C8','vs_C10','vs_C12')})
except FileNotFoundError: pass
