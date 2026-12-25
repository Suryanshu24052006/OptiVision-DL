"""FastAPI inference on an ONNX model (FP32 by default). Needs only onnxruntime + Pillow + numpy (no torch).

uvicorn api.main:app --port 8000
curl -F "file=@sample.png" localhost:8000/predict
"""
import io
import json
import os
import time

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image

MODEL = os.getenv("MODEL_PATH", "models/model_fp32.onnx")
LABELS = os.getenv("LABELS_PATH", "models/labels.json")
IMG, MAX_BYTES = 224, 10 * 2**20
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])
classes = json.loads(open(LABELS).read())
app = FastAPI(title="OptiVision-DL", version="1.0")


def preprocess(raw: bytes) -> np.ndarray:
    # Same as src/data.py eval transform: Resize((224, 224)) bilinear -> /255 -> ImageNet normalize -> CHW
    img = Image.open(io.BytesIO(raw)).convert("RGB").resize((IMG, IMG), Image.BILINEAR)
    return ((np.asarray(img, np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>OptiVision-DL</title><style>
body{font:16px/1.5 system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px;color:#1a1a1a}
h1{margin-bottom:4px}.sub{color:#555;margin-top:0}#drop{border:2px dashed #999;border-radius:8px;padding:28px;text-align:center;cursor:pointer}
img{max-width:100%;max-height:280px;margin-top:16px;border-radius:6px}.bar{background:#e5e5e5;border-radius:4px;height:10px}
.fill{background:#2563eb;height:10px;border-radius:4px}.row{margin:8px 0}.note{font-size:13px;color:#666;margin-top:28px}</style></head>
<body><h1>OptiVision-DL</h1><p class="sub">Pneumonia vs. normal chest X-ray · EfficientNet-B0 · ONNX Runtime on CPU</p>
<label id="drop">Click to choose a chest X-ray (PNG/JPEG)<input id="f" type="file" accept="image/*" hidden></label>
<div id="out"></div><p class="note">Research demo, not a medical device. API docs: <a href="/docs">/docs</a></p>
<script>
document.getElementById('f').onchange=async e=>{const file=e.target.files[0];if(!file)return;const out=document.getElementById('out');
out.innerHTML='<img src="'+URL.createObjectURL(file)+'"><p>Running…</p>';const fd=new FormData();fd.append('file',file);
const r=await fetch('/predict',{method:'POST',body:fd});const j=await r.json();if(!r.ok){out.innerHTML+='<p>'+j.detail+'</p>';return}
let h='<img src="'+URL.createObjectURL(file)+'"><h2>'+j.label+' ('+(j.confidence*100).toFixed(1)+'%)</h2>';
for(const[k,v]of Object.entries(j.probs))h+='<div class="row">'+k+' '+(v*100).toFixed(1)+'%<div class="bar"><div class="fill" style="width:'+(v*100)+'%"></div></div></div>';
out.innerHTML=h+'<p>Model latency: '+j.latency_ms+' ms</p>'}
</script></body></html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return PAGE


@app.get("/health")
def health():
    return {"status": "ok", "model": os.path.basename(MODEL), "classes": classes}


@app.post("/predict")
def predict(file: UploadFile = File(...)):  # sync def -> FastAPI runs it in a threadpool
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "image larger than 10 MB")
    try:
        x = preprocess(raw)
    except Exception:
        raise HTTPException(400, "not a readable image")
    t = time.perf_counter()
    logits = sess.run(None, {"input": x})[0][0]
    ms = (time.perf_counter() - t) * 1e3
    p = np.exp(logits - logits.max()); p /= p.sum()
    return {"label": classes[int(p.argmax())], "confidence": round(float(p.max()), 4),
            "probs": {c: round(float(v), 4) for c, v in zip(classes, p)}, "latency_ms": round(ms, 2)}
