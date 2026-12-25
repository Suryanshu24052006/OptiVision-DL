"""Fine-tune EfficientNet-B0: AMP + class-imbalance loss + early stopping on val Macro-F1."""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

from common import ARCHS, build_model, seed_everything
from data import loaders


class FocalLoss(nn.Module):
    """Multi-class focal loss with per-class alpha: down-weights easy majority-class samples."""
    def __init__(self, alpha: torch.Tensor, gamma: float = 2.0):
        super().__init__(); self.register_buffer("alpha", alpha); self.gamma = gamma

    def forward(self, logits, y):
        logp = F.log_softmax(logits.float(), 1).gather(1, y[:, None]).squeeze(1)  # fp32 for AMP stability
        return (-self.alpha[y] * (1 - logp.exp()) ** self.gamma * logp).mean()


@torch.no_grad()
def evaluate(model, dl, dev) -> float:
    model.eval(); preds, ys = [], []
    for x, y in dl:
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            preds.append(model(x.to(dev, non_blocking=True)).argmax(1).cpu()); ys.append(y)
    return f1_score(torch.cat(ys), torch.cat(preds), average="macro")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True); p.add_argument("--out", default="models")
    p.add_argument("--epochs", type=int, default=30); p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--patience", type=int, default=5)
    p.add_argument("--loss", choices=["focal", "wce"], default="focal"); p.add_argument("--workers", type=int, default=2)
    p.add_argument("--hflip", action="store_true", help="off by default: X-ray laterality matters")
    p.add_argument("--arch", default="b0", help=f"{list(ARCHS)} or any timm model name")
    p.add_argument("--no-pretrained", action="store_true"); p.add_argument("--seed", type=int, default=42)
    a = p.parse_args(); seed_everything(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr, va, classes, w = loaders(a.data, a.bs, a.workers, a.hflip)
    print(f"device={dev} classes={classes} class_weights={w.tolist()}")
    model = build_model(len(classes), not a.no_pretrained, a.arch).to(dev, memory_format=torch.channels_last)
    crit = (FocalLoss(w) if a.loss == "focal" else nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    best, bad, hist = -1.0, 0, []
    for ep in range(a.epochs):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in tr:
            x = x.to(dev, non_blocking=True, memory_format=torch.channels_last); y = y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):  # FP16 tensor cores on T4
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item()
        sched.step()
        f1 = evaluate(model, va, dev)
        hist.append({"epoch": ep, "train_loss": tot / len(tr), "val_macro_f1": f1})
        print(f"ep {ep:02d}  loss {tot / len(tr):.4f}  val_macroF1 {f1:.4f}  {time.time() - t0:.0f}s")
        if f1 > best:
            best, bad = f1, 0
            torch.save({"model": model.state_dict(), "classes": classes, "arch": a.arch}, out / "best.pt")
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop: no val gain for {a.patience} epochs"); break
    (out / "train_log.json").write_text(json.dumps({"best_val_macro_f1": best, "history": hist, "args": vars(a)}, indent=2))
    print(f"best val Macro-F1 {best:.4f} -> {out / 'best.pt'}")


if __name__ == "__main__":
    main()
