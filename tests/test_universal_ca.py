"""Exhaustive local verification and sequence checks of the fixed CA network."""
import hashlib
import json
from pathlib import Path
import torch
from models.universal_ca import UniversalCA,encode_rules
from models.sequence_rule30 import all_sequences


def reference(x,rules):
    left=torch.cat([torch.zeros_like(x[:,:1]),x[:,:-1]],1).long()
    right=torch.cat([x[:,1:],torch.zeros_like(x[:,:1])],1).long()
    return ((rules[:,None]>>(4*left+2*x.long()+right))&1).float()


@torch.no_grad()
def main():
    torch.set_num_threads(1);m=UniversalCA();rules=torch.arange(256);bits=encode_rules(rules)
    original={k:v.clone() for k,v in m.state_dict().items()}
    patterns=all_sequences(3)
    for rule in range(256):
        inputs=torch.cat([patterns,bits[rule].expand(8,-1)],1)
        expected=((rule>>(4*patterns[:,0].long()+2*patterns[:,1].long()+patterns[:,2].long()))&1).float()
        assert torch.equal(m.decoder(inputs),expected)
    # Encoder is x exactly, independent of previous state, including boundaries.
    encoder_inputs=torch.cartesian_prod(torch.tensor([0.,1.]),torch.linspace(0,1,101))
    assert torch.equal(m.encoder(encoder_inputs),encoder_inputs[:,0])
    sequence_bits=0
    for length in range(1,9):
        seq=all_sequences(length);x=seq.repeat(256,1);r=rules.repeat_interleave(len(seq))
        assert torch.equal(m(x,encode_rules(r)),reference(x,r))
        sequence_bits+=x.numel()
    g=torch.Generator().manual_seed(20261122);x=torch.randint(0,2,(256,129),generator=g).float();target=x.clone()
    for _ in range(64):
        x=m(x,bits);target=reference(target,rules);assert torch.equal(x,target)
    assert all(torch.equal(v,original[k]) for k,v in m.state_dict().items())
    out=Path('runs/universal_ca');out.mkdir(exist_ok=True)
    torch.save(m.state_dict(),out/'fixed_network.pt')
    report=dict(rules=256,local_cases=2048,exhaustive_sequence_lengths=[1,8],sequence_output_bits=sequence_bits,
        rollout=dict(rules=256,width=129,steps=64,output_bits=256*129*64),
        parameters=sum(p.numel() for p in m.parameters()),nonzero_weights=sum(int((p!=0).sum()) for p in m.parameters()),
        learned=False,weights_unchanged=True,boundaries='zero outside finite row at every time step',
        proof='Encoder maps (x,h) to x. Each decoder clause is neighborhood equality AND its supplied rule bit; OR selects the unique matching clause. Binary states are closed under the update, so the construction composes for arbitrary finite widths and time steps.',
        checkpoint_sha256=hashlib.sha256((out/'fixed_network.pt').read_bytes()).hexdigest())
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    (out/'weights.json').write_text(json.dumps({k:v.tolist() for k,v in m.state_dict().items()}))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
