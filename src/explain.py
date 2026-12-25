"""Grad-CAM overlays (Selvaraju et al. 2017): does the model look at the defect/lesion,
or at shortcuts such as burned-in text, rulers and image borders?

python src/explain.py --ckpt models/best.pt --images data/xray/test/PNEUMONIA --masks data/masks
With --masks (binary masks, same file stem), prints the share of CAM energy inside the true region.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from common import IMG, cam_layer, load_checkpoint
from data import EXTS, tfms


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="models/best.pt"); p.add_argument("--images", required=True)
    p.add_argument("--out", default="results/gradcam"); p.add_argument("--target", default="", help="class name; default = predicted")
    p.add_argument("--masks", default=""); p.add_argument("--limit", type=int, default=50)
    a = p.parse_args()
    model, classes = load_checkpoint(a.ckpt)
    src, out = Path(a.images), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    paths = [src] if src.is_file() else sorted(f for f in src.rglob("*") if f.suffix.lower() in EXTS)[:a.limit]
    energy = []
    with GradCAM(model=model, target_layers=[cam_layer(model)]) as cam:  # 7x7 map for 224 input
        for path in paths:
            img = Image.open(path).convert("RGB").resize((IMG, IMG))
            x = tfms(False)(img)[None]
            with torch.no_grad():
                probs = model(x).softmax(1)[0]
            pred = int(probs.argmax()); tgt = classes.index(a.target) if a.target else pred
            heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(tgt)])[0]
            rgb = np.asarray(img, dtype=np.float32) / 255
            panel = np.hstack([(rgb * 255).astype(np.uint8), show_cam_on_image(rgb, heat, use_rgb=True)])
            Image.fromarray(panel).save(out / f"{path.stem}__{classes[pred]}_{probs[pred]:.2f}.png")
            mask = next(Path(a.masks).glob(path.stem + ".*"), None) if a.masks else None
            if mask is not None:
                m = np.asarray(Image.open(mask).convert("L").resize((IMG, IMG))) > 127
                energy.append(float((heat * m).sum() / (heat.sum() + 1e-8)))
    print(f"saved {len(paths)} overlays -> {out}")
    if energy:
        print(f"CAM energy inside ground-truth region: mean {np.mean(energy):.3f} over {len(energy)} images")


if __name__ == "__main__":
    main()
