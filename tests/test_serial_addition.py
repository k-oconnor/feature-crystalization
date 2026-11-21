"""Independent integer labels and an explicit capacity witness, not a trained model."""
import torch
from models.serial_addition import SerialAdder,encode,targets,data

def witness():
    m=SerialAdder('logic',7)
    patterns=[(0,0,1),(0,1,0),(1,0,0),(1,1,1),(0,1,1),(1,0,1),(1,1,0)]
    with torch.no_grad():
        m.cell.clause_weights.copy_(torch.tensor(patterns).T*2.-1)
        m.cell.head_weights.zero_();m.cell.head_weights[:4,0]=1;m.cell.head_weights[3:,1]=1
    return m

def main():
    torch.set_num_threads(1);m=witness()
    for bits in [1,2,4,6]:
        pairs=torch.cartesian_prod(torch.arange(2**bits),torch.arange(2**bits));x=encode(pairs[:,0],pairs[:,1],bits)
        expected=((pairs.sum(1)[:,None]>>torch.arange(bits+1))&1).float()
        assert torch.equal(targets(x)[0],expected)
        with torch.no_grad():assert torch.equal(m(x),expected)
    for n in [16,64,256]:
        x=torch.zeros(2,n+1,2);x[0,:n,0]=1;x[0,0,1]=1;x[1,:n]=x[0,:n].flip(-1)
        expected=torch.zeros(2,n+1);expected[:,-1]=1
        with torch.no_grad():assert torch.equal(m(x),expected)
    d=data();assert not set(d['train_ids'].tolist())&set(d['held_ids'].tolist())
    for kind in ['logic','mlp']:
        m=SerialAdder(kind);p=m(d['train']);loss=(p-d['train_y']).square().mean();loss.backward()
        assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters())
    print('PASS: independent sum labels, exhaustive capacity witness up to6-bit operands, carry chains through256 bits, splits and gradients')

if __name__=='__main__':main()
