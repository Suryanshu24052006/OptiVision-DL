# OptiVision-DL

[![CI](https://github.com/Suryanshu24052006/OptiVision-DL/actions/workflows/ci.yml/badge.svg)](https://github.com/Suryanshu24052006/OptiVision-DL/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-INT8-005ced)

**Chest X-ray pneumonia classifier, built for edge deployment.** EfficientNet-B0 is fine-tuned with mixed precision, checked with Grad-CAM, compressed about 3.4× with ONNX INT8 quantization at no accuracy cost, and served as a CPU-only FastAPI service in Docker.

> Research and portfolio project. It is not a medical device and must not be used for diagnosis.

## Highlights

- **End-to-end ML system:** data → training → explainability → quantization → benchmarking → REST API → container → CI.
- **Edge optimization that holds accuracy:** the INT8 model is **4.6 MB vs 15.3 MB** FP32 and matches FP32 top-1 on 100 % of validation images. Plain min-max calibration managed only 65 %; switching to percentile calibration fixed it (see [Engineering notes](#engineering-notes)).
- **Leakage-safe evaluation:** a patient-level split, so no patient appears in both train and test, and Macro-F1 as the headline metric for a 3:1 imbalanced dataset.
- **Explainability:** Grad-CAM overlays plus a quantitative "CAM energy inside the annotated region" score.
- **Tested:** 10 pytest tests run in GitHub Actions. They cover splitting, the loss, ONNX parity, the API preprocessing matching training, and error handling.

## Architecture

```mermaid
flowchart LR
    A[Chest X-rays<br/>patient-level split] --> B[train.py<br/>EfficientNet-B0 · AMP<br/>focal loss · early stop]
    B --> C[best.pt]
    C --> D[explain.py<br/>Grad-CAM]
    C --> E[export_onnx.py]
    E --> F[ONNX FP32]
    F --> G[ONNX FP16]
    F --> H[ONNX INT8<br/>percentile calibration]
    C & F & G & H --> I[bench.py<br/>Macro-F1 · MB · P50/P95]
    H --> J[FastAPI + Docker<br/>CPU inference]
```

| Stage | File | What it does |
|---|---|---|
| Data | [`src/fetch_xray.py`](src/fetch_xray.py), [`src/data.py`](src/data.py) | Downloads the dataset (CC BY 4.0, no login), splits it by patient, and computes inverse-frequency class weights |
| Train | [`src/train.py`](src/train.py) | AMP (FP16 on a T4), focal or weighted-CE loss, cosine LR, early stopping on val Macro-F1 |
| Explain | [`src/explain.py`](src/explain.py) | Grad-CAM overlays; with masks, the share of CAM energy inside the true region |
| Optimize | [`src/export_onnx.py`](src/export_onnx.py) | ONNX FP32 → FP16 and static INT8 (QDQ, per-channel), with a parity check on real images |
| Benchmark | [`src/bench.py`](src/bench.py) | Macro-F1, file size, and P50/P95 latency at batch 1 with fixed threads |
| Serve | [`api/main.py`](api/main.py), [`Dockerfile`](Dockerfile) | Upload page at `/`, `POST /predict`, `GET /health`; torch-free image |
| Quality | [`tests/`](tests), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | pytest suite on every push |

## Results

### Pipeline verification

This run checks that every stage works and that quantization keeps accuracy. It uses a synthetic defect dataset (480 images, 1:3 imbalance), 8 CPU epochs, and an x86 CPU with 4 threads at batch 1.

| Model | Macro-F1 | Size (MB) | P50 (ms) | P95 (ms) |
|---|---|---|---|---|
| PyTorch FP32 | 0.982 | 15.56 | 23.50 | 30.97 |
| ONNX FP32 | 0.982 | 15.27 | 7.98 | 9.61 |
| ONNX FP16 | 0.964 | 7.68 | 7.78 | 9.27 |
| **ONNX INT8** | **0.982** | **4.59** | 10.01 | 12.55 |

Larger backbones, same run:

| Backbone | FP32 Macro-F1 | FP32 MB | INT8 Macro-F1 | INT8 MB | INT8 P50 (ms) |
|---|---|---|---|---|---|
| EfficientNet-B0 | 0.982 | 15.3 | 0.982 | 4.6 | 10.0 |
| EfficientNet-B3 | 1.000 | 40.7 | 0.982 | 11.7 | 17.3 |
| EfficientNetV2-S | 1.000 | 76.9 | 1.000 | 21.7 | 14.4 |

What the numbers show:
- **Runtime:** ONNX Runtime alone makes FP32 inference about 3× faster than eager PyTorch.
- **INT8 size:** INT8 cuts size about 3.4× (about 3.5× for the larger backbones).
- **INT8 latency:** INT8 speeds up the larger V2-S, but not B0 on this CPU. B0's depthwise convolutions are already cheap, and the gain depends on the CPU's INT8 support (VNNI).
- **FP16:** FP16 halves size, but it only speeds things up on a GPU.

### Chest X-ray (Kermany et al., 2018)

*Real-data results are being added: training on the full 5,856-image dataset is in progress.*

## Quickstart

```bash
pip install -r requirements.txt                 # on Colab, torch/torchvision are already installed
python src/fetch_xray.py --out data/xray        # download and split by patient
python src/train.py --data data/xray            # add --arch v2s for a stronger backbone
python src/explain.py --images data/xray/test/PNEUMONIA
python src/export_onnx.py --data data/xray
python src/bench.py --data data/xray
uvicorn api.main:app --port 8000                # open http://localhost:8000
```

Docker:

```bash
docker build -t optivision .
docker run -p 8000:8000 optivision
curl -F "file=@xray.jpeg" localhost:8000/predict
```

Response format (values illustrative):

```json
{"label": "PNEUMONIA", "confidence": 0.97, "probs": {"NORMAL": 0.03, "PNEUMONIA": 0.97}, "latency_ms": 9.8}
```

Tests:

```bash
pytest -q
```

### Backbones

Every script reads the architecture from the checkpoint, so `--arch` is the only flag that changes.

| `--arch` | Pretrained weights (timm) | Params | Use |
|---|---|---|---|
| `b0` (default) | `efficientnet_b0.ra_in1k` | 5.3 M | Edge deployment |
| `b3` | `efficientnet_b3.ra2_in1k` | 12 M | Middle ground |
| `v2s` | `tf_efficientnetv2_s.in21k_ft_in1k` | 21 M | ImageNet-21k pretraining |
| `convnext_t` | `convnext_tiny.fb_in22k_ft_in1k` | 28 M | Accuracy ceiling (`--bs 16` on a T4) |

## Engineering notes

| Decision | Why |
|---|---|
| EfficientNet-B0 | About 10× fewer FLOPs than ResNet-50 at similar ImageNet accuracy, which suits an edge budget |
| Focal loss with inverse-frequency α | The data is 3:1 imbalanced. Plain CE drifts toward the majority class, and accuracy hides that; Macro-F1 doesn't |
| Early stopping on val Macro-F1 | The saved checkpoint is selected on the metric we report |
| Patient-level split | The dataset has several images per patient. A random split leaks patients across splits and inflates scores |
| No horizontal flip | Chest X-rays have laterality: the heart is on the left |
| Eval transform = plain resize | The API reproduces it exactly with PIL; a test checks they agree within 1e-5 |
| **Percentile INT8 calibration** | Min-max calibration let rare activation outliers stretch the INT8 range: top-1 agreement with FP32 fell to 65 % and Macro-F1 from 0.98 to 0.64. Clipping at the 99.999th percentile restored 100 %. If percentile fails on a constant tensor, export falls back to min-max |
| Parity check on real images | On random noise, even FP32 ONNX looked wrong, because noise is far outside the training distribution |
| AMP + early stopping | Fits free Colab T4 limits: FP16 tensor cores and no wasted epochs |
| torch-free serving image | onnxruntime, numpy and Pillow only; much smaller than an image with PyTorch |

## Research & References

| Paper | Used for | Code |
|---|---|---|
| M. Tan, Q. V. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946) | Compound scaling: B0 (5.3 M params, 0.39 GFLOPs) reaches ResNet-50-level ImageNet accuracy (26 M params, 4.1 GFLOPs), which makes it the backbone for an edge latency budget | [`src/common.py`](src/common.py) `build_model()` |
| R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391) | Class-specific heatmaps from the last conv layer's gradients, to check the model attends to lung opacities rather than text markers or borders | [`src/explain.py`](src/explain.py) |
| B. Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Affine mapping `real = scale × (q − zero_point)`: int8 weights and uint8 activations give about 4× smaller models with integer kernels | [`src/export_onnx.py`](src/export_onnx.py) |
| T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002) | Down-weights easy majority-class examples | [`src/train.py`](src/train.py) `FocalLoss` |
| D. S. Kermany et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell 2018. [doi:10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010) | Chest X-ray dataset (CC BY 4.0) | [`src/fetch_xray.py`](src/fetch_xray.py) |

## Repository layout

```
OptiVision-DL/
├── src/            fetch_xray · data · common · train · explain · export_onnx · bench
├── api/            FastAPI service (upload page, /predict, /health)
├── tests/          pytest suite (data, loss, export parity, API)
├── data/           dataset notes (images are not committed)
├── models/         checkpoints and ONNX files (not committed)
├── results/        benchmark tables
├── Dockerfile      CPU inference image
└── .github/        CI workflow
```
