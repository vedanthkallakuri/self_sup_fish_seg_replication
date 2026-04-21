import sys
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import pydensecrf.densecrf as dcrf
from pydensecrf.utils import unary_from_softmax, create_pairwise_bilateral

def CRF(img, output, step):
    img = np.array(img.permute(1, 2, 0).cpu())  # [H, W, C]
    output = output.detach().cpu() # [C, H, W]

    H, W, NLABELS = 520, 960, 2
    pairwise_energy = create_pairwise_bilateral(sdims=(10,10), schan=(0.01,), img=img, chdim=2)

    probs = F.softmax(output, dim=0).cpu().numpy()
    
    U = unary_from_softmax(probs)
    
    d = dcrf.DenseCRF2D(W, H, NLABELS)
    d.setUnaryEnergy(U)
    d.addPairwiseEnergy(pairwise_energy, compat=10)
    
    Q, tmp1, tmp2 = d.startInference()
    
    for _ in range(step):
        d.stepInference(Q, tmp1, tmp2)
    kl = d.klDivergence(Q) / (H*W)
    map_soln = np.argmax(Q, axis=0).reshape((H, W))
    
    return map_soln

class SoftFbetaLoss(nn.Module):
    def __init__(self, beta=0.5, eps=1e-7):
        super().__init__()
        self.beta = beta
        self.eps = eps

    def forward(self, logits, targets):
        # logits: [B, C, H, W], targets: [B, H, W] or [B, 1, H, W]
        num_classes = logits.shape[1]
        if targets.dim() == 4:
            targets = targets.squeeze(1)
        
        probs = torch.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes).permute(0, 3, 1, 2).float()

        tp = (probs * targets_one_hot).sum(dim=(0, 2, 3))
        fp = (probs * (1 - targets_one_hot)).sum(dim=(0, 2, 3))
        fn = ((1 - probs) * targets_one_hot).sum(dim=(0, 2, 3))

        beta2 = self.beta ** 2
        fbeta = (1 + beta2) * tp / ((1 + beta2) * tp + beta2 * fn + fp + self.eps)
        fbeta_fg = fbeta[1]           
        loss = 1 - fbeta_fg
        return loss

