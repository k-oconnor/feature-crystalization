import torch
from torch import nn
from nrn.modules.brn import BanditNRNModule
n=20; k=2; torch.manual_seed(0)
x=torch.randint(0,2,(400,n)).float(); y=x[:,:k].sum(1)%2
m=BanditNRNModule(n,1,[64],[str(i) for i in range(n)],2,2,2,.5,1.96,'dnf',False,0.2,logits=False)
mk=m.model[0].mask
for j in range(mk.shape[1]): mk[0,j]=torch.tensor([0,1])
cells=torch.zeros(4,n); cells[1,1]=1; cells[2,0]=1; cells[3,:2]=1
opt=torch.optim.Adam(m.parameters(),lr=1e-2)
for s in range(3001):
    opt.zero_grad(); p=m(x).reshape(-1).clamp(1e-4,1-1e-4); l=nn.functional.binary_cross_entropy(p,y); l.backward(); opt.step()
    if s%500==0: print(s, round(l.item(),3), [round(v,3) for v in m(cells).reshape(-1).tolist()], "(cells 00,01,10,11; want 0,1,1,0)")
W=m.model[0].weights.detach()[0]  # [nsel,out]
print("clause weights (first 6 clauses) x0,x1:\n", W[:, :6].T)
print("head w stats", m.output_layer.weights.detach().abs().mean().item(), m.output_layer.weights.detach().min().item(), m.output_layer.weights.detach().max().item())
