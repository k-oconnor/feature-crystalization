"""Exact-arithmetic decision certificates for the frozen 11/16-parameter models.

Stored IEEE float weights are treated as exact dyadic rational numbers. All
interval arithmetic is Fraction arithmetic. Sigmoid bounds use a positive-term
Taylor sum for exp with a rational geometric bound on the remaining tail.
This certifies the real-arithmetic network with those exact weights, rather than
every possible implementation's floating-point rounding behavior.
"""
import hashlib,itertools,json
from fractions import Fraction as Q
from pathlib import Path
import torch
from sympy import symbols,SOPform,simplify_logic,Xor,Or,false

ROOT=Path('runs/minimal_sequence')
ZERO=Q(0);ONE=Q(1)

def require(condition,message):
    if not condition:raise ValueError(message)

def exact_tree(v):
    if isinstance(v,list):return [exact_tree(x) for x in v]
    return Q.from_float(v)

def clip(x):return max(ZERO,min(ONE,x))

def affine(lo,hi,w,b):
    low=[];high=[]
    for row,bias in zip(w,b):
        low.append(bias+sum(v*(lo[j] if v>=0 else hi[j]) for j,v in enumerate(row)))
        high.append(bias+sum(v*(hi[j] if v>=0 else lo[j]) for j,v in enumerate(row)))
    return low,high

def exp_bounds(x,n=40):
    """For a>=0, S_n <= exp(a) <= S_n+t_(n+1)/(1-a/(n+2))."""
    a=abs(x);require(a<n+2,'Increase Taylor degree for this argument')
    term=ONE;total=ONE
    for k in range(1,n+1):term*=a/k;total+=term
    first=term*a/(n+1);upper=total+first/(ONE-a/(n+2))
    return (total,upper) if x>=0 else (ONE/upper,ONE/total)

def sigmoid_bounds(lo,hi):
    _,ehi=exp_bounds(-lo);elo,_=exp_bounds(-hi)
    return ONE/(ONE+ehi),ONE/(ONE+elo)

def coarse_interval(lo,hi,denominator=10**6):
    # Widen, never round to nearest. Keeps the exported proof small and legible.
    a=lo*denominator;b=hi*denominator
    return Q(a.numerator//a.denominator,denominator),Q(-((-b.numerator)//b.denominator),denominator)

def logic_block(lo,hi,cw,hw):
    hlow=[];hhigh=[]
    for j in range(len(cw[0])):
        low=ONE;high=ONE
        for i,row in enumerate(cw):
            w=row[j]
            if w>=0:low-=(ONE-lo[i])*w;high-=(ONE-hi[i])*w
            else:low-=hi[i]*(-w);high-=lo[i]*(-w)
        hlow.append(clip(low));hhigh.append(clip(high))
    outlow=[];outhigh=[]
    for k in range(len(hw[0])):
        low=ZERO;high=ZERO
        for j,row in enumerate(hw):
            w=row[k]
            if w>=0:low+=hlow[j]*w;high+=hhigh[j]*w
            else:low+=(ONE-hhigh[j])*(-w);high+=(ONE-hlow[j])*(-w)
        outlow.append(clip(low));outhigh.append(clip(high))
    return outlow,outhigh

def encoder_bounds(kind,w,bit):
    lo=[Q(bit),ZERO];hi=[Q(bit),ONE]
    if kind=='logic':
        a,b=logic_block(lo,hi,w['encoder.clause_weights'],w['encoder.head_weights'])
        return a[0],b[0]
    a,b=affine(lo,hi,w['encoder.hidden.weight'],w['encoder.hidden.bias'])
    a,b=affine([max(ZERO,x) for x in a],[max(ZERO,x) for x in b],w['encoder.output.weight'],w['encoder.output.bias'])
    return coarse_interval(*sigmoid_bounds(a[0],b[0]))

def decoder_bounds(kind,w,lo,hi):
    if kind=='logic':
        a,b=logic_block(lo,hi,w['decoder.clause_weights'],w['decoder.head_weights'])
        return a[0]-Q(1,2),b[0]-Q(1,2)
    a,b=affine(lo,hi,w['decoder.hidden.weight'],w['decoder.hidden.bias'])
    a,b=affine([max(ZERO,x) for x in a],[max(ZERO,x) for x in b],w['decoder.output.weight'],w['decoder.output.bias'])
    # sigmoid(logit)>=1/2 iff logit>=0, eliminating the final transcendental.
    return a[0],b[0]

def json_tree(v):
    if isinstance(v,Q):return str(v)
    if isinstance(v,list):return [json_tree(x) for x in v]
    if isinstance(v,dict):return {k:json_tree(x) for k,x in v.items()}
    return v

def distill(kind,path=None,rule=30):
    path=Path(path) if path is not None else ROOT/f'certified_{kind}.pt';ck=torch.load(path,weights_only=True)
    w={k:exact_tree(v.tolist()) for k,v in ck['model'].items()}
    enc={bit:encoder_bounds(kind,w,bit) for bit in [0,1]}
    cases=[];truth={}
    for left,center,right in itertools.product([None,0,1],[0,1],[None,0,1]):
        l=(ZERO,ZERO) if left is None else enc[left]
        r=(ZERO,ZERO) if right is None else enc[right]
        low,high=decoder_bounds(kind,w,[l[0],Q(center),r[0]],[l[1],Q(center),r[1]])
        # Infer the Boolean result solely from interval sign, WITHOUT teacher labels.
        require(low>0 or high<0,f'Unresolved decision for {kind}: {left,center,right}')
        bit=int(low>0)
        cases.append(dict(left=left,center=center,right=right,lower=low,upper=high,bit=bit,
            lower_display=float(low),upper_display=float(high)))
        if left is not None and right is not None:truth[(left,center,right)]=bit
    for case in cases:
        require(case['bit']==truth[(case['left'] or 0,case['center'],case['right'] or 0)],'Boundary differs from zero-padding semantics')
    variables=symbols('L C R');positive=[list(bits) for bits,bit in sorted(truth.items()) if bit]
    dnf=SOPform(variables,positive)
    require(rule in [30,150],'Supported symbolic forms are Rule30 and Rule150')
    candidate=Xor(variables[0],Or(variables[1],variables[2])) if rule==30 else Xor(*variables)
    require(simplify_logic(Xor(dnf,candidate))==false,f'Extracted function is not Rule {rule}')
    # Every variable is essential: explicit pairs of inputs differing only there.
    essential=[]
    for j in range(3):
        witness=None
        for x in sorted(truth):
            y=list(x);y[j]=1-y[j];y=tuple(y)
            if truth[x]!=truth[y]:witness=[list(x),list(y)];break
        require(witness is not None,'Expected three essential input variables')
        essential.append(dict(variable=str(variables[j]),witness=witness))
    result=dict(rule=rule,kind=kind,checkpoint=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        parameters=sum(v.numel() for v in ck['model'].values()),weights=w,
        encoder_ranges={str(k):list(v) for k,v in enc.items()},cases=cases,
        decision_quantity='output minus 1/2' if kind=='logic' else 'decoder logit',
        truth_table=[dict(inputs=list(x),output=truth[x]) for x in sorted(truth)],
        positive_minterms=positive,extracted_dnf=str(dnf),factored_rule=str(candidate),
        essential_variables=essential,exact_certificate=True,
        proof_scope='Real-arithmetic network with exact stored dyadic weights, arbitrary finite nonempty binary sequences, zero initial states and zero boundaries. Not a floating-point implementation proof or proof-assistant formalization.')
    return result

def main():
    results=[distill(k) for k in ['logic','mlp']]
    require(results[0]['truth_table']==results[1]['truth_table'],'Networks differ')
    out=ROOT/'symbolic_distillation.json';out.write_text(json.dumps(json_tree(results),indent=2))
    sources=[dict(kind=r['kind'],sha256=r['sha256']) for r in results]
    program='''"""Boolean function distilled from both frozen learned networks.

Equivalence is certified by symbolic_distillation.py for exact stored weights.
"""
SOURCES = '''+repr(sources)+'''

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
'''
    (ROOT/'distilled_rule30.py').write_text(program)
    for r in results:
        print(r['kind'],r['parameters'],r['extracted_dnf'],'=',r['factored_rule'])
        print('exact state ranges',r['encoder_ranges'])
    print('PASS: 36 exact-rational decision bounds; symbolic equivalence; boundary reduction; essential-variable witnesses')

if __name__=='__main__':main()
