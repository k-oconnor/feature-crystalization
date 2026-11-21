from nrn.modules.brn import BanditNRNModule
import itertools
n=12
print("layers, nsel, neg -> trainable params")
for L in [[16],[32],[64],[128],[64,32,16]]:
    row=[]
    for ns in [3,4,6,8]:
        for neg in [False,True]:
            m=BanditNRNModule(n,1,L,[str(i) for i in range(n)],ns,ns,ns,.5,1.96,'dnf',neg,0.2)
            row.append(f"ns{ns}{'+neg' if neg else ''}:{sum(p.numel() for p in m.parameters() if p.requires_grad)}")
    print(L," ".join(row))
print("MLP baseline (12-256-1):",12*256+256+256+1)
