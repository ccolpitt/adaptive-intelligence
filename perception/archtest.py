import time, sys
from perception.core import *
champ=load_champion()
obs=make_positions(3000,1,champ); test=make_positions(1000,99,champ,exclude=position_keys(obs))
VK=dict(cells=(6,),shift=2,noise=(0,0.1))
rng=np.random.default_rng(0)
P=render_batch(obs,rng,VK); L=np.stack([obs_to_labels(o) for o in obs])
Pt=render_batch(test,rng,VK); Lt=np.stack([obs_to_labels(o) for o in test])
net=FrontEnd(16); t=time.time(); net=train_frontend(P[:1000],L[:1000],0,epochs=30,net=net)
print("v2 ch16",n_params(net),reading_scores(net,Pt,Lt),time.time()-t,flush=True)
