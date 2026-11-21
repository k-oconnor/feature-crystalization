import torch, nrn_fast
from nrn.modules.brn import BanditNRNModule
torch.manual_seed(0); p=97
m=BanditNRNModule(2*p,p,[48,16],[str(i) for i in range(2*p)],16,16,8,.5,1.96,'dnf',False,0.2,logits=False)
print("params",sum(q.numel() for q in m.parameters() if q.requires_grad))
x=(torch.rand(8,2*p)>.5).float()
a=m(x); nrn_fast.patch(); b=m(x); print("max abs diff",(a-b).abs().max().item(), a.shape)
import time; x=(torch.rand(512,2*p)>.5).float(); t=time.time(); y=m(x); y.sum().backward(); print("fwd+bwd 512:",round(time.time()-t,2),"s")
