"""Boolean function distilled from both frozen learned networks.

Equivalence is certified by symbolic_distillation.py for exact stored weights.
"""
SOURCES = [{'kind': 'logic', 'sha256': '789e7f2680e19de784763d97ccf816ad99ed43b8ab699f8caab000a3781f02f1'}, {'kind': 'mlp', 'sha256': 'ce223e1d1fe3d519047ed366a81d759c059e7abcb397c3e09f6b8d9eee0b138b'}]

def local_rule(left, center, right):
    if any(x not in (0,1) for x in (left,center,right)):
        raise ValueError("Expected binary inputs")
    return int(bool(left) ^ (bool(center) or bool(right)))

def update(bits):
    bits=list(bits)
    if not bits or any(x not in (0,1) for x in bits):
        raise ValueError("Expected a nonempty binary sequence")
    padded=[0]+bits+[0]
    return [local_rule(*padded[i:i+3]) for i in range(len(bits))]
