"""Independent exhaustive checks of the frozen transition intervention."""
from pathlib import Path
import tempfile
import torch
from experiments.search_minimal_sequence import make
from models.sequence_rule30 import all_sequences, rule30_step
from analysis.symbolic_distillation import distill


def main():
    torch.set_num_threads(1)
    root=Path('runs/rule30_weight_space')
    before=torch.load(root/'before.pt',weights_only=True)['model']
    after=torch.load(root/'crossing.pt',weights_only=True)['model']
    changed={k:v.clone() for k,v in before.items()}
    changed['decoder.head_weights'][0,0]=after['decoder.head_weights'][0,0]
    reverted={k:v.clone() for k,v in after.items()}
    reverted['decoder.head_weights'][0,0]=before['decoder.head_weights'][0,0]
    model=make('logic',1,1,2,8,'positive0.25')
    with tempfile.TemporaryDirectory() as tmp,torch.no_grad():
        for name,state,correct in [('before',before,False),('crossing',after,True),
                                   ('change_one',changed,True),('revert_one',reverted,False)]:
            model.load_state_dict(state);errors=0
            for length in range(1,13):
                x=all_sequences(length)
                errors+=int(((model(x)>=.5)!=rule30_step(x).bool()).sum())
            assert (errors==0)==correct,(name,errors)
            path=Path(tmp)/f'{name}.pt';torch.save(dict(model=state),path)
            try:distill('logic',path)
            except ValueError:assert not correct,name
            else:assert correct,name
    print('PASS: all binary strings length1..12 and independent symbolic distillation agree for before/crossing/change-one/revert-one models')


if __name__=='__main__':main()
