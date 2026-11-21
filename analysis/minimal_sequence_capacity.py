"""Constructive capacity bounds, separate from random-initialization learning."""
import json
from pathlib import Path
import torch
from models.sequence_rule30 import SequenceLogic,all_sequences,rule30_step
from models.sequence_mlp import SequenceMLP

def construct(kind):
    if kind=='logic':
        m=SequenceLogic(state=1,encoder_clauses=1,decoder_clauses=2)
        with torch.no_grad():
            for p in m.parameters():p.zero_()
            m.encoder.clause_weights[0,0]=1;m.encoder.head_weights[0,0]=1
            m.decoder.clause_weights.copy_(torch.tensor([[-1.,1.],[.5,-1.],[.5,-1.]]))
            m.decoder.head_weights.fill_(1.2)
    else:
        m=SequenceMLP(state=1,encoder_hidden=1,decoder_hidden=2)
        with torch.no_grad():
            for p in m.parameters():p.zero_()
            m.encoder.hidden.weight[0,0]=1
            m.encoder.output.weight.fill_(20);m.encoder.output.bias.fill_(-10)
            m.decoder.hidden.weight.copy_(torch.tensor([[-2.,1.,1.],[2.,-1.,-1.]]))
            m.decoder.hidden.bias.copy_(torch.tensor([0.,-1.]))
            m.decoder.output.weight.fill_(20);m.decoder.output.bias.fill_(-10)
    return m

@torch.no_grad()
def main():
    torch.set_num_threads(1);rows=[]
    for kind in ['logic','mlp']:
        m=construct(kind);counts=[]
        for length in list(range(1,13))+[100,1000]:
            x=all_sequences(length) if length<=12 else torch.randint(0,2,(128,length),generator=torch.Generator().manual_seed(424242)).float()
            p=m(x);y=rule30_step(x)
            errors=int(((p>=.5)!=y.bool()).sum());assert errors==0
            counts.append(dict(length=length,bits=x.numel(),errors=errors,min_margin=float(((2*y-1)*(p-.5)).min())))
        row=dict(kind=kind,parameters=sum(p.numel() for p in m.parameters()),source='Hand-constructed capacity witness, NOT learned',checks=counts)
        rows.append(row);print(kind,row['parameters'],'capacity witness passed',flush=True)
    out=Path('runs/minimal_sequence');out.mkdir(exist_ok=True)
    (out/'capacity.json').write_text(json.dumps(rows,indent=2))

if __name__=='__main__':main()
