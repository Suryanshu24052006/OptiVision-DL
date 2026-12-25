import torch
import torch.nn.functional as F

from train import FocalLoss


def test_focal_equals_ce_when_gamma_zero():
    logits, y = torch.randn(16, 3), torch.randint(0, 3, (16,))
    assert torch.allclose(FocalLoss(torch.ones(3), gamma=0)(logits, y), F.cross_entropy(logits, y), atol=1e-6)


def test_focal_downweights_easy_examples():
    logits, y = torch.tensor([[4.0, -4.0], [0.1, 0.0]]), torch.tensor([0, 0])
    per = [FocalLoss(torch.ones(2))(logits[i:i + 1], y[i:i + 1]) / F.cross_entropy(logits[i:i + 1], y[i:i + 1])
           for i in range(2)]
    assert per[0] < 0.01 < per[1]  # confident-correct sample is almost ignored
