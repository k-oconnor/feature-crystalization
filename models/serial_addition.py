"""Sum-supervised bit-serial addition with an unsupervised recurrent state."""
import torch
from torch import nn
from models.restricted_nrn import RestrictedNRN
from models.sequence_mlp import MLPBlock

class SerialAdder(nn.Module):
    def __init__(self,kind='logic',width=16,state=1,init='positive'):
        super().__init__();self.kind=kind;self.state=state
        self.cell=RestrictedNRN(inputs=2+state,clauses=width,outputs=1+state,clause_scale=.5) if kind=='logic' else MLPBlock(2+state,width,1+state)
        if kind=='logic' and init=='positive':
            with torch.no_grad():self.cell.head_weights.abs_()
    def forward(self,x,return_states=False):
        h=x.new_zeros(len(x),self.state);ys=[];states=[]
        for i in range(x.shape[1]):
            states.append(h);z=self.cell(torch.cat([x[:,i],h],dim=1));ys.append(z[:,0]);h=z[:,1:]
        p=torch.stack(ys,1)
        return (p,torch.stack(states,1)) if return_states else p

def encode(a,b,bits):
    shifts=torch.arange(bits)
    x=torch.stack([((a[:,None]>>shifts)&1),((b[:,None]>>shifts)&1)],-1).float()
    return torch.nn.functional.pad(x,(0,0,0,1))

def targets(x):
    """Independent integer carry recursion; carry is diagnostic only."""
    carry=torch.zeros(len(x),dtype=torch.long);ys=[];cs=[]
    for i in range(x.shape[1]):
        cs.append(carry.clone());total=x[:,i].long().sum(1)+carry;ys.append(total%2);carry=total//2
    return torch.stack(ys,1).float(),torch.stack(cs,1)

def data():
    pairs=torch.cartesian_prod(torch.arange(16),torch.arange(16));x=encode(pairs[:,0],pairs[:,1],4)
    y=(((pairs.sum(1)[:,None]>>torch.arange(5))&1).float())
    assert torch.equal(targets(x)[0],y)
    ids=torch.randperm(256,generator=torch.Generator().manual_seed(11212026))
    g=torch.Generator().manual_seed(84931)
    monitor=torch.nn.functional.pad(torch.randint(0,2,(64,16,2),generator=g).float(),(0,0,0,1))
    return dict(train=x[ids[:192]],train_y=y[ids[:192]],held=x[ids[192:]],held_y=y[ids[192:]],long=monitor,long_y=targets(monitor)[0],train_ids=ids[:192],held_ids=ids[192:])
