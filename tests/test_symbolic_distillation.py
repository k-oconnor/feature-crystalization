"""Independent numerical cross-checks and adversarial checks of the certificate."""
from decimal import Decimal,localcontext
from fractions import Fraction
import tempfile
from pathlib import Path
import torch
from analysis.symbolic_distillation import distill,exp_bounds,ROOT

def main():
    with localcontext() as ctx:
        ctx.prec=100
        for value in [-10,-5,-1,0,1,5,10]:
            lo,hi=exp_bounds(Fraction(value));truth=Decimal(value).exp()
            dlo=Decimal(lo.numerator)/Decimal(lo.denominator)
            dhi=Decimal(hi.numerator)/Decimal(hi.denominator)
            if not dlo<=truth<=dhi:raise AssertionError('Exponential enclosure failure')
    for kind in ['logic','mlp']:
        r=distill(kind)
        if [v['output'] for v in r['truth_table']] != [0,1,1,1,1,0,0,0]:raise AssertionError('Wrong truth table')
        ck=torch.load(ROOT/f'certified_{kind}.pt',weights_only=True)
        if kind=='logic':ck['model']['decoder.head_weights'].zero_()
        else:
            ck['model']['decoder.output.weight'].zero_();ck['model']['decoder.output.bias'].fill_(-10)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'broken.pt';torch.save(ck,path)
            try:distill(kind,path)
            except ValueError:pass
            else:raise AssertionError('Accepted a broken model')
    print('PASS: independent high-precision exponential checks; both extracted truth tables; both corrupted models rejected')

if __name__=='__main__':main()
