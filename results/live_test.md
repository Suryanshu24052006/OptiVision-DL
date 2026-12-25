# Live deployment test

- **Endpoint:** https://suryanshu1000-optivision-dl.static.hf.space (Hugging Face static Space, ONNX Runtime Web 1.20.1, WASM)
- **Date:** 2026-12-25
- **Model:** EfficientNet-B0 after quantization-aware training, ONNX INT8 Conv-only QDQ (4.5 MB)
- **Inputs:** 100 random images from the held-out official test split (seed 0), full resolution, bundled with the Space; each comes with the Python ONNX Runtime prediction for comparison
- **Client:** Chrome 156 on Windows, 16 logical CPUs, single-threaded WASM (the page is not cross-origin isolated)

## Functional checks

| Check | Result |
|---|---|
| Page loads and the model initializes | PASS (4.5 MB model fetched in about 3.3 s) |
| Sample thumbnails classify on click | PASS |
| All 100 test images classified without errors | PASS |
| Agreement with the Python ONNX Runtime pipeline ≥ 95 % | **PASS (99 %)** |

## Accuracy on live predictions

| Macro-F1 | Accuracy |
|---|---|
| 0.9109 | 0.920 |

Confusion matrix (rows = true, columns = predicted):

| | NORMAL | PNEUMONIA |
|---|---|---|
| **NORMAL** | 30 | 6 |
| **PNEUMONIA** | 2 | 62 |

## Latency (in-browser model inference, ms)

| P50 | P95 |
|---|---|
| 75 | 92 |

## History

| Deployment | Model | Agreement with Python | Macro-F1 (100 images) |
|---|---|---|---|
| 1 | INT8, epoch 1, canvas resize | 86 % | 0.768 |
| 2 | INT8, epoch 1, Pillow-exact resize | 92 % | 0.767 |
| 3 | FP32, final epoch 7 | 100 % | 0.849 |
| 4 (current) | INT8 after QAT, Conv-only (4.5 MB) | **99 %** | **0.911** |

## Bugs found by live testing

1. **Tainted canvas.** Images redirect to Hugging Face's CDN (another origin), so `getImageData` threw a SecurityError. Fixed by loading images through `fetch()` as blobs.
2. **Preprocessing mismatch.** Canvas resizing is not Pillow's antialiased bilinear filter. Fixed by porting Pillow's resampler to JavaScript, verified in Node to be within ±1 gray level of Pillow. Input tensors now match Python.
3. **Transient CDN errors.** One failed request aborted the run. Fixed with fetch retries and exponential backoff.
4. **INT8 kernel divergence.** With identical inputs, the browser and desktop INT8 models still disagreed on 8 % of images, because INT8 is far from FP32 on real X-rays (81–90 % agreement). Fixed by quantization-aware training plus Conv-only quantization (see the README), which brought INT8 to 98.2 % agreement with FP32 and browser parity to 99 %.
