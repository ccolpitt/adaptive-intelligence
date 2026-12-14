"""All arms of exp-130 to exp-133. (exp, arm name, network kind, target game, stages taught first, random-winner control)"""
K2, K3, K4 = "d44k2", "d44k3", "d44k4"
S3, S23, S2_3, S24 = ((K3,),), (((K2, K3),)), ((K2,), (K3,)), (((K2, K4),))
ARMS = []
# exp-130: the limit, reproduced on new random starts (network told nothing about length)
ARMS += [("exp130", "plain_scratch_k4", "plain", K4, None, False),
         ("exp130", "plain_k3_to_k4", "plain", K4, S3, False),
         ("exp130", "plain_rwk3_to_k4", "plain", K4, S3, True),
         ]
# exp-131: the length given as an input
for kind in ("kin",):
    ARMS += [("exp131", f"{kind}_scratch_k4", kind, K4, None, False),
             ("exp131", f"{kind}_k3_to_k4", kind, K4, S3, False),
             ("exp131", f"{kind}_k2then3_to_k4", kind, K4, S2_3, False),
             ("exp131", f"{kind}_mix23_to_k4", kind, K4, S23, False),
             ("exp131", f"{kind}_rwmix23_to_k4", kind, K4, S23, True)]
# exp-132: line and length kept apart inside the network
for kind in ("rec", "run", "runk"):
    ARMS += [("exp132", f"{kind}_scratch_k4", kind, K4, None, False),
             ("exp132", f"{kind}_mix23_to_k4", kind, K4, S23, False)]
ARMS += [("exp132", "runk_rwmix23_to_k4", "runk", K4, S23, True)]
# exp-133: a game whose length differs from game to game; a length never asked for
ARMS += [("exp133", "kin_mix24_to_k3", "kin", K3, S24, False), ("exp133", "kin_scratch_k3", "kin", K3, None, False),
         ("exp133", "runk_mix24_to_k3", "runk", K3, S24, False), ("exp133", "runk_k2only_to_k3", "runk", K3, ((K2,),), False),
         ("exp133", "runk_scratch_k3", "runk", K3, None, False)]
# exp-134: controls added after seeing exp-133 (written down before they ran)
ARMS += [("exp134", "runk_k4only_to_k3", "runk", K3, ((K4,),), False), ("exp134", "runk_rwmix24_to_k3", "runk", K3, S24, True)]
