"""Capacity witnesses (not learned) and independently checked Rule150 labels."""
import json
from pathlib import Path
import torch
from models.sequence_rule30 import SequenceLogic,all_sequences,rule30_step,elementary_step
from models.sequence_mlp import SequenceMLP
from analysis.symbolic_distillation import distill,json_tree

def construct(kind):
    m=SequenceLogic(state=1,encoder_clauses=1,decoder_clauses=3) if kind=='logic' else SequenceMLP(state=1,encoder_hidden=1,decoder_hidden=3)
    with torch.no_grad():
        for p in m.parameters():p.zero_()
        if kind=='logic':
            m.encoder.clause_weights[0,0]=1;m.encoder.head_weights[0,0]=1
            m.decoder.clause_weights.copy_(torch.tensor([[1/3,.5,1.]]).repeat(3,1))
            m.decoder.head_weights[:,0]=torch.tensor([.4,-.4,.2])
        else:
            m.encoder.hidden.weight[0,0]=1;m.encoder.output.weight.fill_(20);m.encoder.output.bias.fill_(-10)
            m.decoder.hidden.weight.fill_(1);m.decoder.hidden.bias.copy_(torch.tensor([0.,-1.,-2.]))
            m.decoder.output.weight.copy_(torch.tensor([[20.,-40.,40.]]));m.decoder.output.bias.fill_(-10)
    return m

@torch.no_grad()
def main():
    torch.set_num_threads(1);out=Path('runs/rule150');out.mkdir(exist_ok=True);rows=[]
    for length in range(1,13):
        x=all_sequences(length);padded=torch.nn.functional.pad(x,(1,1)).bool()
        expected=(padded[:,:-2]^padded[:,1:-1]^padded[:,2:]).float()
        torch.testing.assert_close(elementary_step(x,150),expected,rtol=0,atol=0)
        torch.testing.assert_close(elementary_step(x,30),rule30_step(x),rtol=0,atol=0)
    for kind in ['logic','mlp']:
        m=construct(kind)
        for length in list(range(1,13))+[100,1000]:
            x=all_sequences(length) if length<=12 else torch.randint(0,2,(128,length)).float()
            if not torch.equal(m(x)>=.5,elementary_step(x,150).bool()):raise AssertionError((kind,length))
        path=out/f'capacity_{kind}.pt';torch.save(dict(rule=150,model=m.state_dict(),source='Hand constructed; NOT learned'),path)
        r=distill(kind,path,rule=150);r['source']='Hand constructed; NOT learned';rows.append(r)
        print('PASS capacity witness',kind,r['parameters'],r['factored_rule'])
    (out/'capacity.json').write_text(json.dumps(json_tree(rows),indent=2))
    print('PASS: independent parity labels and backward-compatible Rule30 targets at lengths1..12')

if __name__=='__main__':main()
