"""End-to-end: untrained B0 checkpoint -> ONNX FP32/FP16/INT8 -> FastAPI predictions."""
import importlib
import io
import json
import sys

import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image

from common import IMG, build_model
from data import tfms


@pytest.fixture(scope="module")
def exported(tiny_dataset, tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    torch.manual_seed(0)
    torch.save({"model": build_model(2, pretrained=False).eval().state_dict(), "classes": ["defect", "normal"],
                "arch": "b0"}, out / "best.pt")
    import export_onnx
    sys.argv = ["export_onnx.py", "--ckpt", str(out / "best.pt"), "--data", str(tiny_dataset),
                "--out", str(out), "--calib", "8"]
    export_onnx.main()
    return out


def test_onnx_files_and_sizes(exported):
    mb = {k: (exported / f"model_{k}.onnx").stat().st_size / 2**20 for k in ("fp32", "fp16", "int8")}
    assert 14 < mb["fp32"] < 18 and mb["fp16"] < 0.55 * mb["fp32"] and mb["int8"] < 0.35 * mb["fp32"]
    assert json.loads((exported / "labels.json").read_text()) == ["defect", "normal"]


def test_onnx_fp32_matches_torch(exported):
    from common import load_checkpoint
    model, _ = load_checkpoint(exported / "best.pt")
    x = torch.randn(2, 3, IMG, IMG)
    with torch.no_grad():
        ref = model(x).numpy()
    y = ort.InferenceSession(str(exported / "model_fp32.onnx")).run(None, {"input": x.numpy()})[0]
    assert np.abs(y - ref).max() < 1e-3


@pytest.fixture(scope="module")
def client(exported, monkeypatch_module):
    monkeypatch_module.setenv("MODEL_PATH", str(exported / "model_int8.onnx"))
    monkeypatch_module.setenv("LABELS_PATH", str(exported / "labels.json"))
    from fastapi.testclient import TestClient
    import api.main
    return TestClient(importlib.reload(api.main).app), importlib.reload(api.main)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch(); yield mp; mp.undo()


def _png(seed=0):
    buf = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, (300, 240, 3), dtype=np.uint8)).save(buf, "PNG")
    return buf.getvalue()


def test_api_preprocess_matches_training_eval_transform(client):
    _, mod = client
    raw = _png(1)
    ref = tfms(False)(Image.open(io.BytesIO(raw)).convert("RGB")).numpy()
    assert np.abs(mod.preprocess(raw)[0] - ref).max() < 1e-5


def test_api_health_and_predict(client):
    c, _ = client
    assert c.get("/health").json()["status"] == "ok"
    r = c.post("/predict", files={"file": ("x.png", _png(), "image/png")}).json()
    assert r["label"] in ("defect", "normal") and abs(sum(r["probs"].values()) - 1) < 1e-3 and r["latency_ms"] > 0


def test_api_rejects_bad_input(client):
    c, _ = client
    assert c.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")}).status_code == 400


def test_api_serves_demo_page(client):
    c, _ = client
    r = c.get("/")
    assert r.status_code == 200 and "OptiVision-DL" in r.text and "/predict" in r.text
