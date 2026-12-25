"""ImageFolder loaders with class weights, plus a leakage-safe train/val/test splitter.

Layout expected by every script:  <root>/{train,val,test}/<class_name>/*.png|jpg
Split a flat <src>/<class>/* folder:  python src/data.py --src raw/chest_xray --dst data/xray --group "person\\d+"
"""
import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T

from common import IMG, MEAN, STD

EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def tfms(train: bool, hflip: bool = False) -> T.Compose:
    # Eval = plain resize, so api/main.py can reproduce it with PIL alone (no torchvision in the image).
    aug = [T.Resize((IMG, IMG))]
    if train:
        aug = [T.RandomResizedCrop(IMG, scale=(0.8, 1.0), ratio=(0.9, 1.1)), T.RandomRotation(10),
               T.ColorJitter(brightness=0.2, contrast=0.2)] + ([T.RandomHorizontalFlip()] if hflip else [])
    return T.Compose(aug + [T.ToTensor(), T.Normalize(MEAN, STD)])


def eval_dataset(root, split: str) -> datasets.ImageFolder:
    return datasets.ImageFolder(Path(root) / split, tfms(False))


def loaders(root, bs: int = 32, workers: int = 2, hflip: bool = False):
    tr = datasets.ImageFolder(Path(root) / "train", tfms(True, hflip))
    va = eval_dataset(root, "val")
    assert tr.classes == va.classes, "train/val class folders differ"
    counts = torch.bincount(torch.tensor(tr.targets), minlength=len(tr.classes)).float()
    weights = counts.sum() / (len(counts) * counts)  # inverse frequency, mean ~= 1
    kw = dict(batch_size=bs, num_workers=workers, pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)
    return (DataLoader(tr, shuffle=True, drop_last=len(tr) > bs, **kw), DataLoader(va, **kw), tr.classes, weights)


def split(src, dst, val: float = 0.15, test: float = 0.15, group: str = "", seed: int = 42) -> None:
    """Stratified split by class; `group` regex keeps all images of one patient/part in one split."""
    rng = random.Random(seed)
    for cls in sorted(p for p in Path(src).iterdir() if p.is_dir()):
        groups = defaultdict(list)
        for f in sorted(cls.rglob("*")):
            if f.suffix.lower() in EXTS:
                m = re.search(group, f.name) if group else None
                groups[m.group(0) if m else f.name].append(f)
        keys = sorted(groups); rng.shuffle(keys)
        n_te, n_va = round(len(keys) * test), round(len(keys) * val)
        parts = {"test": keys[:n_te], "val": keys[n_te:n_te + n_va], "train": keys[n_te + n_va:]}
        for name, ks in parts.items():
            out = Path(dst) / name / cls.name
            out.mkdir(parents=True, exist_ok=True)
            for k in ks:
                for f in groups[k]:
                    shutil.copy2(f, out / f.name)
        print(cls.name, {k: sum(len(groups[g]) for g in v) for k, v in parts.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True); p.add_argument("--dst", required=True)
    p.add_argument("--val", type=float, default=0.15); p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--group", default="", help=r'regex for a group id in file names, e.g. "person\d+"')
    a = p.parse_args()
    split(a.src, a.dst, a.val, a.test, a.group)
