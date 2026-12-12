import numpy as np, json
b=np.load('out/variance_probe_champion.npy'); n=np.load('out/variance_probe_near.npy')
print(b.shape)
two=slice(0,42); three=slice(42,200)
for name,s in (('two-move (42)',two),('three-move (158)',three)):
    print(name,'champion',b[:,s].mean().round(4),'near',n[:,s].mean().round(4))
print('per rung all', b.mean(axis=(1,2)).round(3))
print('per rung two', b[:,two].mean(axis=(1,2)).round(3),'three',b[:,three].mean(axis=(1,2)).round(3))
a=b.mean(axis=(0,2)); c=n.mean(axis=(0,2))
print('corr per opening champion vs near', np.corrcoef(a,c)[0,1])
print('seat', b.mean(axis=(0,1)))
print('var of opening means', a.var(), 'game var', b.var(), 'ratio',a.var()/b.var())
