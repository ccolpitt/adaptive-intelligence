import json,sys
r=json.load(open(sys.argv[1]))
for k,v in r.items():
    s=v.get('struct',{})
    print(k,'ok',v.get('all_ok',v.get('ok')),'H',v.get('H'),'d',v.get('d'),'expo',v['expo_new'],'sec',round(v['seconds'],1),'held',round(v.get('held_above_maj',0),2),'parked',v.get('parked'),'order',round(s.get('order_all',0),2) if s else '', {a:round(b,2) for a,b in s.get('sym_pairs',{}).items()} if s else '')
