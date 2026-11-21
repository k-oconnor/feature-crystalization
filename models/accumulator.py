"""Four-bit ADD/HOLD/RESET accumulator with unspecified recurrent memory."""
import torch
from torch import nn
from models.restricted_nrn import RestrictedNRN
from models.sequence_mlp import MLPBlock

ADD,HOLD,RESET=0,1,2

class Accumulator(nn.Module):
    def __init__(self,kind='logic',width=128,state=4):
        super().__init__();self.kind=kind;self.state=state
        self.cell=RestrictedNRN(inputs=7+state,clauses=width,outputs=4+state,clause_scale=.25) if kind=='logic' else MLPBlock(7+state,width,4+state)
    def forward(self,x,return_states=False):
        h=x.new_zeros(len(x),self.state);ys=[];hs=[]
        for i in range(x.shape[1]):
            hs.append(h);z=self.cell(torch.cat([x[:,i],h],1));ys.append(z[:,:4]);h=z[:,4:]
        p=torch.stack(ys,1)
        return (p,torch.stack(hs,1),h) if return_states else p

def encode(commands,operands):
    operands=torch.where(commands==ADD,operands,0)
    bits=((operands[...,None]>>torch.arange(4))&1).float()
    return torch.cat([torch.nn.functional.one_hot(commands,3).float(),bits],-1)

def labels(commands,operands):
    value=torch.zeros(len(commands),dtype=torch.long);ys=[];old=[]
    for i in range(commands.shape[1]):
        old.append(value.clone());cmd=commands[:,i]
        value=torch.where(cmd==ADD,(value+operands[:,i])%16,value)
        value=torch.where(cmd==RESET,0,value);ys.append(((value[:,None]>>torch.arange(4))&1).float())
    return torch.stack(ys,1),torch.stack(old,1)

def programs(count,length,seed):
    g=torch.Generator().manual_seed(seed)
    u=torch.rand(count,length,generator=g);cmd=torch.where(u<.6,0,torch.where(u<.85,1,2))
    arg=torch.randint(0,16,(count,length),generator=g);arg=torch.where(cmd==ADD,arg,0)
    y,old=labels(cmd,arg)
    return dict(x=encode(cmd,arg),y=y,commands=cmd,operands=arg,old_register=old)

def dataset():
    for seed in range(20261121,20261221):
        train=programs(512,8,seed);covered=set(zip(train['old_register'].flatten().tolist(),train['commands'].flatten().tolist(),train['operands'].flatten().tolist()))
        if len(covered)==288:break
    else:raise RuntimeError('Training must cover all288 local register/instruction transitions')
    return dict(train=train,held=programs(128,8,32818),long=programs(64,32,57129),train_seed=seed,transition_coverage=len(covered))
