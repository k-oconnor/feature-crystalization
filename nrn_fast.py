"""Memory-efficient first-layer forward for nrn LukasiewiczChannelAndBlock (identical math, no [B,C,out,in] repeat)."""
import torch
from nrn.nn.blocks import LukasiewiczChannelAndBlock
from nrn.utils.operations import val_clamp
_orig = LukasiewiczChannelAndBlock.forward
def fast_forward(self, x):
    if x.ndim != 2:
        return _orig(self, x)
    xg = x[:, self.mask]                                  # [B,C,out,nsel]  (mask: [C,out,nsel])
    w = self.weights.transpose(-2, -1)                    # [C,out,nsel]
    sign = (w.detach() >= 0).float(); aw = w.abs()
    tot = ((1 - xg) * (aw * sign)).sum(-1) + (xg * (aw * (1 - sign))).sum(-1)   # [B,C,out]
    return val_clamp(self.bias - tot).unsqueeze(2)        # [B,C,1,out]  (matches original output shape)
def patch(): LukasiewiczChannelAndBlock.forward = fast_forward
