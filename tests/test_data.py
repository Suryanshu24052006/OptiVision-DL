import numpy as np
import torch
from PIL import Image

from data import loaders, split


def test_split_keeps_patients_together(tmp_path):
    src = tmp_path / "raw" / "PNEUMONIA"; src.mkdir(parents=True)
    for p in range(20):
        for k in range(3):
            Image.new("RGB", (8, 8)).save(src / f"person{p}_bacteria_{k}.jpeg")
    split(tmp_path / "raw", tmp_path / "out", val=0.2, test=0.2, group=r"person\d+")
    owners = {}
    for f in (tmp_path / "out").rglob("*.jpeg"):
        pid = f.name.split("_")[0]
        owners.setdefault(pid, set()).add(f.parts[-3])
    assert len(owners) == 20 and all(len(s) == 1 for s in owners.values())


def test_class_weights_are_inverse_frequency(tiny_dataset, tmp_path):
    extra = tiny_dataset / "train" / "normal"
    for i in range(8):  # make "normal" 2x as frequent
        Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(extra / f"extra_{i}.png")
    _, _, classes, w = loaders(tiny_dataset, bs=4, workers=0)
    assert classes == ["defect", "normal"]
    assert torch.allclose(w, torch.tensor([24 / (2 * 8), 24 / (2 * 16)]))
    for f in extra.glob("extra_*.png"):
        f.unlink()
