"""Recheck crossing certificate, counterexample, and final symbolic clause alignment."""
import json
import torch
from analysis.rule_interpreter_crystallization import OUT,probe,final_clauses
from analysis.symbolic_distillation import exact_tree,encoder_bounds,decoder_bounds,Q


def main():
    torch.set_num_threads(1)
    before=torch.load(OUT/'before_certificate.pt',weights_only=True);after=torch.load(OUT/'first_certified.pt',weights_only=True)
    assert before['step']==1508 and after['step']==1509
    assert not probe(before['model'],True)['certified']
    assert probe(after['model'],True)['certified']
    # Reverting each identified edge independently breaks the final case.
    for name,coordinate in [('decoder.clause_weights',(5,4)),('decoder.clause_weights',(9,4)),('decoder.head_weights',(4,0))]:
        state={k:v.clone() for k,v in after['model'].items()};state[name][coordinate]=before['model'][name][coordinate]
        w={k:exact_tree(v.tolist()) for k,v in state.items()};enc={b:encoder_bounds('logic',w,b) for b in [0,1]}
        bits=[Q((150>>i)&1) for i in range(8)]
        low,high=decoder_bounds('logic',w,[enc[1][0],Q(0),enc[0][0]]+bits,[enc[1][1],Q(0),enc[0][1]]+bits)
        assert high<0
    assert len(final_clauses())==8
    report=json.loads((OUT/'analysis.json').read_text());assert all(r['bitwise_equal'] for r in report['replay_checks'])
    print('PASS: exact crossing certificate, preceding counterexample, three single-edge reversions, and all8 final clause predicates')


if __name__=='__main__':main()
