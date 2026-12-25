"""Quantization-aware fine-tuning (Jacob et al. 2018) for the ONNX Runtime INT8 export.

INT8 rounding is simulated with fake quantization (straight-through gradients) at the points ONNX Runtime
quantizes for Conv/Gemm: per-channel symmetric int8 weights and per-tensor uint8 inputs, with ranges from
percentile calibration. BatchNorm statistics stay frozen (a frozen BN is a per-channel affine map, so
per-channel weight quantization matches the BN-folded weights ONNX Runtime uses). The FP32 model is the
teacher (KL distillation) so the student keeps its predictions.

python src/qat.py --ckpt models/best.pt --data data/xray --diagnose      # what breaks under INT8?
python src/qat.py --ckpt models/best.pt --data data/xray --out models/qat.pt --epochs 2
python src/export_onnx.py --ckpt models/qat.pt --data data/xray --out models_qat --quant-ops conv
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from common import load_checkpoint, seed_everything
from data import eval_dataset, loaders


class FakeQuant:
    """Fake-quantizes every Conv2d/Linear's input (uint8) and weight (int8 per output channel)."""

    def __init__(self, model: nn.Module, weights: bool = True, acts: bool = True):
        self.layers = [m for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
        self.weights, self.acts, self.ranges, self.handles, self.samples = weights, acts, {}, [], {}

    @torch.no_grad()
    def calibrate(self, model, dl, n_batches: int, pct: float = 99.999):
        """Per-tensor input ranges from random value samples, clipped at the given percentile."""
        def grab(m, inp):
            x = inp[0].detach().flatten()
            self.samples.setdefault(m, []).append(x[torch.randint(0, x.numel(), (min(x.numel(), 50_000),))])
        hs = [m.register_forward_pre_hook(grab) for m in self.layers]
        model.eval()
        for i, (x, _) in enumerate(dl):
            if i >= n_batches:
                break
            model(x)
        for h in hs:
            h.remove()
        for m, v in self.samples.items():
            v = torch.cat(v)
            lo, hi = torch.quantile(v, (100 - pct) / 100).item(), torch.quantile(v, pct / 100).item()
            lo, hi = min(lo, 0.0), max(hi, 0.0)  # range must contain 0
            scale = max(hi - lo, 1e-8) / 255
            self.ranges[m] = (scale, int(round(-lo / scale)))
        self.samples.clear()

    def attach(self):
        for m in self.layers:
            self.handles.append(m.register_forward_pre_hook(self._pre))
            m._orig_forward = m.forward
            m.forward = self._wrap(m)

    def detach(self):
        for h in self.handles:
            h.remove()
        for m in self.layers:
            m.forward = m._orig_forward
        self.handles.clear()

    def _pre(self, m, inp):
        if not self.acts:
            return None
        scale, zp = self.ranges[m]
        return (torch.fake_quantize_per_tensor_affine(inp[0], scale, zp, 0, 255),)

    def _wrap(self, m):
        def fwd(x):
            w = m.weight
            if self.weights:
                s = w.detach().abs().flatten(1).amax(1).clamp_min(1e-8) / 127
                w = torch.fake_quantize_per_channel_affine(w, s, torch.zeros_like(s, dtype=torch.int32), 0, -128, 127)
            if isinstance(m, nn.Linear):
                return F.linear(x, w, m.bias)
            return m._conv_forward(x, w, m.bias)
        return fwd


@torch.no_grad()
def predict(model, dl):
    model.eval()
    return torch.cat([model(x) for x, _ in dl])


def agreement(a, b):
    return (a.argmax(1) == b.argmax(1)).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="models/best.pt"); p.add_argument("--data", required=True)
    p.add_argument("--out", default="models/qat.pt"); p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-5); p.add_argument("--bs", type=int, default=32)
    p.add_argument("--calib-batches", type=int, default=8); p.add_argument("--kd", type=float, default=1.0)
    p.add_argument("--diagnose", action="store_true"); p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(); seed_everything(0); torch.set_num_threads(8)
    teacher, classes = load_checkpoint(a.ckpt)
    student = copy.deepcopy(teacher)
    val = eval_dataset(a.data, "val")
    val_dl = DataLoader(val, batch_size=64, num_workers=a.workers)
    calib = Subset(eval_dataset(a.data, "train"), np.random.default_rng(0).permutation(len(eval_dataset(a.data, "train")))[:a.calib_batches * a.bs].tolist())
    ref = predict(teacher, val_dl)

    fq = FakeQuant(student); fq.calibrate(student, DataLoader(calib, batch_size=a.bs), a.calib_batches); fq.attach()
    if a.diagnose:
        for w, act in ((True, False), (False, True), (True, True)):
            fq.weights, fq.acts = w, act
            print(f"simulated INT8 weights={w!s:5} activations={act!s:5} -> val top-1 agreement with FP32 {agreement(predict(student, val_dl), ref):.4f}")
        return

    print(f"before QAT: simulated-INT8 agreement {agreement(predict(student, val_dl), ref):.4f}")
    tr, _, _, w = loaders(a.data, a.bs, a.workers)
    opt = torch.optim.AdamW([q for q in student.parameters() if q.requires_grad], lr=a.lr, weight_decay=0)
    for ep in range(a.epochs):
        student.train()
        for m in student.modules():  # freeze BN statistics (and affine stays trainable)
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.eval()
        t0, tot = time.time(), 0.0
        for x, y in tr:
            with torch.no_grad():
                t = teacher(x)
            s = student(x)
            loss = F.cross_entropy(s, y, weight=w) + a.kd * F.kl_div(F.log_softmax(s, 1), F.softmax(t, 1), reduction="batchmean")
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item()
        print(f"QAT ep {ep}: loss {tot / len(tr):.4f}  simulated-INT8 agreement {agreement(predict(student, val_dl), ref):.4f}  {time.time() - t0:.0f}s", flush=True)
    fq.detach()
    torch.save({"model": student.state_dict(), "classes": classes, "arch": torch.load(a.ckpt, map_location="cpu").get("arch", "b0")}, a.out)
    print(f"FP32 agreement after QAT (fake quant off): {agreement(predict(student, val_dl), ref):.4f} -> {a.out}")


if __name__ == "__main__":
    main()
