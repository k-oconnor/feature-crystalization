"""Check every recorded invariant directly and reject a corrupted output head."""
import hashlib,itertools,json
from pathlib import Path
import torch
from analysis.serial_addition import cell_bounds
from analysis.symbolic_distillation import exact_tree,Q

def verify(state,kind,intervals):
    w={k:exact_tree(v.tolist()) for k,v in state.items()}
    for initial in [False,True]:
        for c,a,b in itertools.product([0] if initial else [0,1],[0,1],[0,1]):
            decision,nxt=cell_bounds(kind,w,a,b,(Q(0),Q(0)) if initial else intervals[c]);total=a+b+c
            if not(decision[0]>0 if total%2 else decision[1]<0):return False
            lo,hi=intervals[total//2]
            if not(lo<=nxt[0] and nxt[1]<=hi):return False
    return True

def main():
    proofs=json.loads(Path('runs/serial_addition/certificates.json').read_text())
    assert proofs
    for proof in proofs:
        p=Path(proof['checkpoint']);assert hashlib.sha256(p.read_bytes()).hexdigest()==proof['sha256']
        ck=torch.load(p,weights_only=True);intervals={int(k):tuple(Q(x) for x in v) for k,v in proof['intervals'].items()}
        assert verify(ck['model'],ck['kind'],intervals)
        bad={k:v.clone() for k,v in ck['model'].items()}
        if ck['kind']=='logic':bad['cell.head_weights'][:,0]=0
        else:bad['cell.output.weight'][0]=0;bad['cell.output.bias'][0]=-10
        assert not verify(bad,ck['kind'],intervals)
    print('PASS:',len(proofs),'checkpoint hashes, all invariant transitions and initial cases; corrupted sum heads rejected')

if __name__=='__main__':main()
