# OptiVision-DL

[![CI](https://github.com/Suryanshu24052006/OptiVision-DL/actions/workflows/ci.yml/badge.svg)](https://github.com/Suryanshu24052006/OptiVision-DL/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Web%20%7C%20CPU-005ced)
[![Live demo](https://img.shields.io/badge/demo-live-34d399)](https://suryanshu1000-optivision-dl.static.hf.space)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)
[![Release](https://img.shields.io/github/v/release/Suryanshu24052006/OptiVision-DL)](https://github.com/Suryanshu24052006/OptiVision-DL/releases)

**Chest X-ray pneumonia classifier, built for edge deployment.** EfficientNet-B0 is fine-tuned with mixed precision, checked with Grad-CAM, and exported to ONNX in FP32, FP16 and INT8, with quantization-aware training for INT8. A **4.5 MB INT8 model** runs **entirely in the browser** (ONNX Runtime Web), and a CPU-only FastAPI service runs in Docker. **Test Macro-F1 0.900** on the official 624-image test set.

### ▶ [Live demo](https://suryanshu1000-optivision-dl.static.hf.space): runs in your browser, no server, images never leave your device

[![OptiVision-DL live demo](docs/demo_hero.jpg)](https://suryanshu1000-optivision-dl.static.hf.space)

> Research and portfolio project. It is not a medical device and must not be used for diagnosis.

**Jump to:** [Results](#results) · [Architecture](#architecture) · [Quickstart](#quickstart) · [Engineering notes](#engineering-notes) · [References](#research--references)

## Results at a glance

| Test Macro-F1 | In-browser latency | Browser vs Python agreement | Model size | Tests |
|:---:|:---:|:---:|:---:|:---:|
| **0.900** (INT8, 624 held-out X-rays) | **75 ms** P50 (WASM, 1 thread) | **99 %** on the live deployment | **4.5 MB** INT8 (3.4× smaller than FP32) | 11 pytest tests in CI |

## Highlights

- **End-to-end ML system:** data → training → explainability → quantization → benchmarking → in-browser and REST deployment → CI.
- **Edge deployment:** the 4.5 MB INT8 model classifies an X-ray in **~75 ms in the browser** on WebAssembly, with **99 % agreement** with the Python pipeline. Preprocessing is ported from Pillow so browser inputs match training pixel for pixel.
- **Quantization, debugged end to end:** post-training INT8 changed 1 in 10 predictions. I traced the loss to activation quantization (weights alone keep 99.5 %), kept SE gates and conv outputs in FP32, and added **quantization-aware training**. The result is a **4.5 MB INT8 model with 98.2 % agreement with FP32 and test Macro-F1 0.900**. See [details](#quantization-aware-training-qat).
- **Leakage-safe evaluation:** a patient-level split, plus 170 patient IDs shared by the official train and test sets excluded from training. Macro-F1 is the headline metric for this 3:1 imbalanced dataset.
- **Explainability that finds problems:** Grad-CAM shows some pneumonia predictions attend to image borders and laterality markers. That's a known shortcut in this dataset, documented [below](#explainability-grad-cam).
- **Tested in CI and in production:** 11 pytest tests run in GitHub Actions, and a live test runs the deployed model on 100 held-out X-rays from the demo page itself.

**Tech stack:** Python · PyTorch · timm · torchvision · scikit-learn · pytorch-grad-cam · ONNX · ONNX Runtime (CPU and Web/WASM) · FastAPI · Docker · GitHub Actions · Hugging Face Spaces · JavaScript

## Architecture

[![Animated 3D diagram of how OptiVision-DL works](docs/how-it-works-3d.webp)](https://suryanshu24052006.github.io/Suryanshu24052006/#optivision)

<sub>Click the diagram to rotate it in 3D.</sub>

```mermaid
flowchart LR
    A[Chest X-rays<br/>patient-level split] --> B[train.py<br/>EfficientNet-B0 · AMP<br/>focal loss · early stop]
    B --> C[best.pt]
    C --> D[explain.py<br/>Grad-CAM]
    C --> E[export_onnx.py]
    E --> F[ONNX FP32]
    F --> G[ONNX FP16]
    C --> Q[qat.py<br/>fake-quant fine-tune]
    Q --> H[ONNX INT8<br/>Conv-only QDQ]
    C & F & G & H --> I[bench.py<br/>Macro-F1 · MB · P50/P95]
    F --> J[FastAPI + Docker<br/>CPU inference]
    F --> K[Browser demo<br/>ONNX Runtime Web]
```

| Stage | File | What it does |
|---|---|---|
| Data | [`src/fetch_xray.py`](src/fetch_xray.py), [`src/data.py`](src/data.py) | Downloads the dataset (CC BY 4.0, no login), splits it by patient, and computes inverse-frequency class weights |
| Train | [`src/train.py`](src/train.py) | AMP (FP16 on a T4), focal or weighted-CE loss, cosine LR, early stopping on val Macro-F1 |
| Explain | [`src/explain.py`](src/explain.py) | Grad-CAM overlays; with masks, the share of CAM energy inside the true region |
| Optimize | [`src/qat.py`](src/qat.py), [`src/export_onnx.py`](src/export_onnx.py) | Quantization-aware fine-tuning with an FP32 teacher; ONNX FP32 → FP16 and static INT8 (QDQ, per-channel, `--quant-ops conv`), with a parity check on real images |
| Benchmark | [`src/bench.py`](src/bench.py) | Macro-F1, file size, and P50/P95 latency at batch 1 with fixed threads |
| Serve (browser) | [`web/index.html`](web/index.html), [`scripts/deploy_hf.py`](scripts/deploy_hf.py) | ONNX Runtime Web demo with a built-in live test, deployed to a Hugging Face static Space |
| Serve (API) | [`api/main.py`](api/main.py), [`Dockerfile`](Dockerfile) | Upload page at `/`, `POST /predict`, `GET /health`; torch-free image (FP32 by default; set `MODEL_PATH` for FP16/INT8) |
| Quality | [`tests/`](tests), [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | pytest suite on every push |

## Results

### Live deployment test

Run on the deployed page ([Live test section](https://suryanshu1000-optivision-dl.static.hf.space/#test)) with the QAT INT8 model (4.5 MB) on 100 random held-out test X-rays (seed 0) at full resolution, in Chrome with single-threaded WASM. Full report: [`results/live_test.md`](results/live_test.md).

| Prediction | Live test |
|---|---|
| ![Prediction on a held-out pneumonia X-ray](docs/demo_prediction.jpg) | ![Live test on the deployed demo](docs/demo_live_test.jpg) |

| Macro-F1 | Accuracy | Latency P50 / P95 | Agreement with Python ONNX Runtime |
|---|---|---|---|
| 0.911 | 92.0 % | 75 / 92 ms | **99 %** |

Most errors are NORMAL images predicted as PNEUMONIA (6 of 36 normals, vs 2 of 64 pneumonias missed). That's the safer direction for a screening tool, but it means lower specificity. The previous FP32 deployment scored 0.849 on the same 100 images; the QAT model's gain is consistent with its higher test-set score.

Live testing found and fixed three deployment bugs:

| Symptom | Cause | Fix |
|---|---|---|
| Test hung on the first image | The CDN serves images from another origin, so reading their pixels from a canvas raised a SecurityError | Load images through `fetch()` as blobs |
| Only 86 % agreement with Python | The browser's canvas resize is not Pillow's antialiased bilinear filter | Ported Pillow's resampler to JS; checked within ±1 gray level of Pillow in Node |
| One failed request aborted the run | Transient CDN errors on redirected files | Retries with exponential backoff |

### Precision formats (official test set, 624 images)

Final model: epoch 7 of 25 (best val Macro-F1 0.975). Measured with `src/bench.py` on an Intel x86 CPU with 4 threads at batch 1. Full table: [`results/benchmark.md`](results/benchmark.md).

| Model | Test Macro-F1 | Size (MB) | P50 (ms) | P95 (ms) | Top-1 agreement with FP32 (val) |
|---|---|---|---|---|---|
| PyTorch FP32 | 0.891 | 15.56 | 23.2 | 29.7 | (reference) |
| ONNX FP32 | **0.891** | 15.27 | 7.5 | 9.7 | 100 % |
| ONNX FP16 | 0.889 | **7.68** | **5.8** | **7.1** | 100 % |
| ONNX INT8, post-training (all ops) | 0.856 | 4.59 | 7.5 | 11.0 | 90.2 % |

- **ONNX Runtime alone** is 3× faster than eager PyTorch at identical accuracy.
- **FP16** halves the size and is the fastest on this CPU, with no accuracy loss.
- **Post-training INT8 fails here.** Quantizing every op changes about 1 in 10 predictions. Calibration settings alone (percentile, min-max, symmetric activations, excluding the first and last layers) never passed 90 % agreement on validation. The fix is described next.
- **What the browser serves:** the QAT INT8 model (4.5 MB, below), which agrees with the Python pipeline on 99 % of images. The earlier post-training INT8 agreed on only 92 %, because browser and desktop integer kernels round differently.

### Quantization-aware training (QAT)

Diagnosis first ([`src/qat.py --diagnose`](src/qat.py)), simulating INT8 in PyTorch on the validation set:

| Simulated INT8 | Agreement with FP32 |
|---|---|
| Weights only (per-channel int8) | 99.5 % |
| Conv inputs only (uint8) | 97.0 % |
| ONNX Runtime default (also quantizes conv outputs, SE sigmoid/mul, residual adds) | 90.2 % |

So weights were never the problem: the loss comes from activations, and mostly from quantizing the ops around EfficientNet's squeeze-excite gates. The fix has two parts:

1. **Conv-only INT8** (`export_onnx.py --quant-ops conv`): int8 weights and uint8 inputs for every Conv/Gemm, with SE gates, residual adds and conv outputs left in FP32.
2. **QAT** (Jacob et al.): two epochs of fine-tuning with fake quantization at exactly those points (straight-through gradients), frozen BatchNorm statistics, and KL distillation from the FP32 model.

| INT8 model | Agreement with original FP32 (val) | Test Macro-F1 | Size (MB) |
|---|---|---|---|
| Post-training, all ops | 89.7 % | 0.856 | 4.59 |
| Post-training, Conv-only | 95.8 % | 0.887 | 4.46 |
| **QAT, Conv-only** | **98.2 %** | **0.900** | **4.46** |

The QAT INT8 model clears the 98 % bar and scores slightly higher on test than the original FP32 model (0.900 vs 0.891). All choices were made on validation; the test set was scored once at the end. The trade-off: with conv outputs in FP32, ONNX Runtime dequantizes weights instead of running fused integer kernels, so CPU latency rises (13 ms vs 6 ms for FP32 on the same run). That's fine for a download-size-bound browser demo, but not where raw CPU speed matters.

- **Val vs test gap (0.975 vs 0.891):** the official test set was collected separately from train, a known shift in this dataset. Training ran out of RAM in epoch 11, after three epochs without improvement; the best checkpoint was already saved.

### Explainability (Grad-CAM)

![Grad-CAM examples](docs/gradcam_examples.jpg)

These heatmaps come from the final model. The NORMAL examples attend broadly to the lung fields. Several PNEUMONIA examples attend to **image borders, shoulders, and the region around the "R" laterality marker** instead of lung opacities. This shortcut is documented for this pediatric dataset: the pneumonia and normal images differ in acquisition details. High test accuracy alone would hide it, and it's why Grad-CAM is part of the pipeline. Mitigations to try include lung-field cropping or masking, and border and marker augmentation.

### Pipeline verification (synthetic data)

A synthetic defect dataset (480 images, 1:3 imbalance, 8 CPU epochs) checks that every stage runs for every backbone. Measured on an x86 CPU with 4 threads at batch 1.

| Backbone | FP32 Macro-F1 | FP32 MB | INT8 Macro-F1 | INT8 MB | ONNX FP32 P50 (ms) | INT8 P50 (ms) |
|---|---|---|---|---|---|---|
| EfficientNet-B0 | 0.982 | 15.3 | 0.982 | 4.6 | 8.0 | 10.0 |
| EfficientNet-B3 | 1.000 | 40.7 | 0.982 | 11.7 | 16.0 | 17.3 |
| EfficientNetV2-S | 1.000 | 76.9 | 1.000 | 21.7 | 26.8 | 14.4 |
| ConvNeXt-T | 1.000 | 106.2 | 1.000 | 27.2 | 37.2 | 24.3 |

What the numbers show:
- **Runtime:** ONNX Runtime makes FP32 about 3× faster than eager PyTorch for B0 (8.0 vs 23.5 ms).
- **INT8 size:** INT8 cuts size 3.4–3.9×.
- **INT8 latency:** INT8 speeds up the larger models (V2-S, ConvNeXt-T) but not B0, whose depthwise convolutions are already cheap.
- **Calibration:** plain min-max calibration managed only 65 % INT8 agreement here; percentile calibration restored 100 %.

## Quickstart

```bash
pip install -r requirements.txt                 # on Colab, torch/torchvision are already installed
python src/fetch_xray.py --out data/xray        # download and split by patient
python src/train.py --data data/xray            # add --arch v2s for a stronger backbone
python src/explain.py --images data/xray/test/PNEUMONIA
python src/export_onnx.py --data data/xray
python src/qat.py --data data/xray --out models/qat.pt      # optional: quantization-aware INT8
python src/export_onnx.py --ckpt models/qat.pt --data data/xray --out models_qat --quant-ops conv
python src/bench.py --data data/xray
uvicorn api.main:app --port 8000                # open http://localhost:8000
```

Use the trained models without retraining: download `model_fp32.onnx` and `labels.json` from the [v1.0.0 release](https://github.com/Suryanshu24052006/OptiVision-DL/releases/tag/v1.0.0) into `models/`, then start the API or Docker image.

```bash
gh release download v1.0.0 -R Suryanshu24052006/OptiVision-DL -D models -p "model_fp32.onnx" -p "labels.json"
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
| **Percentile INT8 calibration** | On the synthetic set, min-max calibration let rare activation outliers stretch the INT8 range: agreement with FP32 fell to 65 %, and clipping at the 99.999th percentile restored 100 %. Real X-rays are harder: see [Precision formats](#precision-formats-official-test-set-624-images). If percentile fails on a constant tensor, export falls back to min-max |
| Parity check on a random real sample | Noise inputs made even FP32 look wrong, and the first N files of a class-sorted folder (all one class) made INT8 look perfect. The check now uses 256 random val images from both classes |
| AMP + early stopping | Fits free Colab T4 limits: FP16 tensor cores and no wasted epochs |
| torch-free serving image | onnxruntime, numpy and Pillow only; much smaller than an image with PyTorch |

## Next steps

- **Integer-only INT8:** extend QAT to conv outputs and the SE gates so ONNX Runtime can fuse integer kernels and INT8 becomes faster, not just smaller.
- **Reduce shortcut learning:** lung-field segmentation and cropping, plus augmentation that removes borders and laterality markers, then re-check Grad-CAM energy inside the lungs.
- **Threshold tuning** on validation to trade false positives against missed pneumonia, reported with sensitivity and specificity.
- **External validation** on a second chest X-ray source to measure the domain shift.

## Research & References

| Paper | Used for | Code |
|---|---|---|
| M. Tan, Q. V. Le. *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML 2019. [arXiv:1905.11946](https://arxiv.org/abs/1905.11946) | Compound scaling: B0 (5.3 M params, 0.39 GFLOPs) reaches ResNet-50-level ImageNet accuracy (26 M params, 4.1 GFLOPs), which makes it the backbone for an edge latency budget | [`src/common.py`](src/common.py) `build_model()` |
| R. R. Selvaraju et al. *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017. [arXiv:1610.02391](https://arxiv.org/abs/1610.02391) | Class-specific heatmaps from the last conv layer's gradients, to check the model attends to lung opacities rather than text markers or borders | [`src/explain.py`](src/explain.py) |
| B. Jacob et al. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference.* CVPR 2018. [arXiv:1712.05877](https://arxiv.org/abs/1712.05877) | Affine mapping `real = scale × (q − zero_point)`: int8 weights and uint8 activations give about 4× smaller models with integer kernels | [`src/qat.py`](src/qat.py), [`src/export_onnx.py`](src/export_onnx.py) |
| T.-Y. Lin et al. *Focal Loss for Dense Object Detection.* ICCV 2017. [arXiv:1708.02002](https://arxiv.org/abs/1708.02002) | Down-weights easy majority-class examples | [`src/train.py`](src/train.py) `FocalLoss` |
| D. S. Kermany et al. *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell 2018. [doi:10.1016/j.cell.2018.02.010](https://doi.org/10.1016/j.cell.2018.02.010) | Chest X-ray dataset (CC BY 4.0) | [`src/fetch_xray.py`](src/fetch_xray.py) |

## License

Code: [MIT](LICENSE). Dataset: Kermany et al. (2018), CC BY 4.0. The sample X-rays in the demo are from that dataset.

## Repository layout

```
OptiVision-DL/
├── src/            fetch_xray · data · common · train · explain · qat · export_onnx · bench
├── web/            in-browser demo (ONNX Runtime Web, live test)
├── scripts/        deploy_hf.py (Hugging Face Space) · live_test.py (API endpoint test)
├── api/            FastAPI service (upload page, /predict, /health)
├── docs/           screenshots and figures
├── tests/          pytest suite (data, loss, QAT, export parity, API)
├── data/           dataset notes (images are not committed)
├── models/         checkpoints and ONNX files (not committed)
├── results/        benchmark tables
├── Dockerfile      CPU inference image
└── .github/        CI workflow
```
