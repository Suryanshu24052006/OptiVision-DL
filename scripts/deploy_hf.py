"""Deploy OptiVision-DL to a Hugging Face Space (needs `hf auth login` with a write token).

static (default, free): web/index.html runs the model (--precision int8|fp16|fp32) in the visitor's browser with ONNX Runtime Web.
    Bundles N random held-out test X-rays, each with the Python ONNX Runtime prediction, for the page's live test.
docker: the FastAPI service from Dockerfile (Hugging Face requires a PRO plan for Docker Spaces).

python scripts/deploy_hf.py --space <user>/OptiVision-DL --models models --data data/xray
"""
import argparse
import json
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CARD = """---
title: OptiVision-DL
emoji: 🩻
colorFrom: blue
colorTo: indigo
sdk: {sdk}
{port}license: cc-by-4.0
short_description: Chest X-ray pneumonia classifier, EfficientNet-B0 + ONNX
---

# OptiVision-DL: live demo

Classifies a chest X-ray as NORMAL or PNEUMONIA with EfficientNet-B0 exported to ONNX.
{how}

Source code: {repo}

Research demo, not a medical device. Sample images: Kermany et al., Cell 2018, CC BY 4.0.
"""


def bundle_samples(t: Path, data: Path, model: Path, classes: list, n: int, showcase: int, info: dict) -> None:
    import os
    os.environ["MODEL_PATH"], os.environ["LABELS_PATH"] = str(model), str(model.parent / "labels.json")
    from api.main import preprocess  # exact serving preprocessing
    files = [(f, c) for c in classes for f in sorted((data / "test" / c).glob("*"))]
    random.Random(0).shuffle(files)
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    (t / "samples").mkdir()
    tests = []
    for f, c in files[:n]:
        logits = sess.run(None, {"input": preprocess(f.read_bytes())})[0][0]
        shutil.copy(f, t / "samples" / f.name)
        tests.append({"file": f.name, "label": c, "python_pred": classes[int(np.argmax(logits))]})
    show = [s for c in classes for s in [x for x in tests if x["label"] == c][:showcase]]
    (t / "samples" / "manifest.json").write_text(json.dumps({"model": info, "test": tests, "showcase": show}, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--space", required=True); p.add_argument("--models", default="models")
    p.add_argument("--data", default="data/xray"); p.add_argument("--mode", choices=["static", "docker"], default="static")
    p.add_argument("--n", type=int, default=100); p.add_argument("--showcase", type=int, default=4)
    p.add_argument("--precision", choices=["int8", "fp16", "fp32"], default="int8")
    p.add_argument("--repo", default="https://github.com/Suryanshu24052006/OptiVision-DL")
    a = p.parse_args()
    models = Path(a.models)
    classes = json.loads((models / "labels.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        if a.mode == "static":
            shutil.copy(ROOT / "web" / "index.html", t / "index.html")
            src = models / f"model_{a.precision}.onnx"
            shutil.copy(src, t / "model.onnx")
            shutil.copy(models / "labels.json", t / "labels.json")
            info = {"precision": a.precision.upper(), "mb": round(src.stat().st_size / 2**20, 1),
                    "fp32_mb": round((models / "model_fp32.onnx").stat().st_size / 2**20, 1)}
            bundle_samples(t, Path(a.data), src, classes, a.n, a.showcase, info)
            card = dict(sdk="static", port="", how="It runs entirely in your browser with ONNX Runtime Web: no server, and images never leave your device.")
        else:
            for f in ("Dockerfile", "requirements-api.txt"):
                shutil.copy(ROOT / f, t / f)
            shutil.copytree(ROOT / "api", t / "api", ignore=shutil.ignore_patterns("__pycache__"))
            (t / "models").mkdir()
            for f in ("model_int8.onnx", "labels.json"):
                shutil.copy(models / f, t / "models" / f)
            card = dict(sdk="docker", port="app_port: 8000\n", how="FastAPI service on CPU; API docs at `/docs`.")
        (t / "README.md").write_text(CARD.format(repo=a.repo, **card), encoding="utf-8")
        api = HfApi()
        api.create_repo(a.space, repo_type="space", space_sdk=a.mode, exist_ok=True)
        api.upload_folder(folder_path=t, repo_id=a.space, repo_type="space", commit_message=f"Deploy INT8 model ({a.mode})")
    user, name = a.space.split("/")
    print(f"Space: https://huggingface.co/spaces/{a.space}\nApp:   https://{user.lower()}-{name.lower().replace('_', '-')}.static.hf.space"
          if a.mode == "static" else f"Space: https://huggingface.co/spaces/{a.space}")


if __name__ == "__main__":
    main()
