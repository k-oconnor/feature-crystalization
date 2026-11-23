"""Check the mathematical identities that make the contrasts interpretable."""
import torch
from experiments.gate_constraint_ablation import Ablation
from experiments.logic_grokking_control import LogicClassifier


def main():
    torch.set_num_threads(1)
    x=torch.cartesian_prod(torch.arange(53),torch.arange(53))
    torch.manual_seed(2)
    torch.randperm(2809)
    original=LogicClassifier(.006)
    logic=Ablation('logic')
    assert torch.equal(logic.embedding.weight,original.embedding.weight)
    assert torch.equal(logic.w,original.logic.clause_weights)
    assert torch.equal(logic.v,original.logic.head_weights)
    with torch.no_grad():
        torch.testing.assert_close(logic(x),torch.logit(original(x),eps=1e-6),atol=3e-6,rtol=1e-5)
        raw=Ablation('raw_head')
        for variant in ['free_head_bias','free_both_biases']:
            torch.testing.assert_close(raw(x),Ablation(variant)(x),atol=0,rtol=0)
        torch.testing.assert_close(logic(x),Ablation('logic_ste')(x),atol=3e-6,rtol=1e-5)
        source=torch.load('runs/mlp_grokking_control/grokking/step_000000.pt',weights_only=False)
        mlp=Ablation('mlp')
        for name,value in mlp.state_dict().items():
            assert torch.equal(value,source['model'][name]),name
        # Verify ReLU=AND even for large weights and saturated conjunctions.
        for scale in [.006,.02,1.]:
            w=torch.empty(256,128).uniform_(-scale,scale)
            inputs=torch.rand(32,256)
            z=inputs@w+1-w.clamp(min=0).sum(0)
            gate=(1-(1-inputs)@w.clamp(min=0)-inputs@(-w).clamp(min=0)).clamp(0,1)
            torch.testing.assert_close(z.relu(),gate,atol=2e-5,rtol=2e-5)
    print('PASS: original logic equivalence; paired initial functions; upstream MLP initialization; constrained ReLU identity')


if __name__=='__main__':
    main()
