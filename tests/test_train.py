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


def test_fake_quant_is_close_and_detach_restores_model():
    import copy

    from torch.utils.data import DataLoader, TensorDataset

    from common import build_model
    from qat import FakeQuant

    torch.manual_seed(0)
    model = build_model(2, pretrained=False).eval()
    x = torch.rand(4, 3, 64, 64)
    with torch.no_grad():
        ref = model(x)
    q = copy.deepcopy(model)
    fq = FakeQuant(q)
    fq.calibrate(q, DataLoader(TensorDataset(x, torch.zeros(4)), batch_size=2), n_batches=2)
    assert len(fq.ranges) == len(fq.layers) > 0
    fq.attach()
    out = q(x)
    assert not torch.equal(out, ref) and torch.allclose(out, ref, atol=0.5)  # quantized, but close
    out.sum().backward()  # straight-through estimator keeps gradients flowing
    assert all(m.weight.grad is not None for m in fq.layers)
    fq.detach()
    with torch.no_grad():
        assert torch.allclose(q(x), ref, atol=1e-6)
