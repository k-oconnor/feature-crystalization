"""Modular addition mod p, one-hot a|b inputs (2p binary features), p-way classification."""
import torch
def data(p=97, frac=0.5, seed=0):
    a,b=torch.meshgrid(torch.arange(p),torch.arange(p),indexing="ij"); a,b=a.reshape(-1),b.reshape(-1)
    X=torch.zeros(p*p,2*p); X[torch.arange(p*p),a]=1; X[torch.arange(p*p),p+b]=1
    y=(a+b)%p; perm=torch.randperm(p*p,generator=torch.Generator().manual_seed(seed)); n=int(frac*p*p)
    return X[perm[:n]],y[perm[:n]],X[perm[n:]],y[perm[n:]]
