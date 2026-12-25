# Live deployment test

- **Endpoint:** https://suryanshu1000-optivision-dl.static.hf.space (Hugging Face static Space, ONNX Runtime Web 1.20.1, WASM)
- **Date:** 2026-12-25
- **Model:** final EfficientNet-B0, ONNX FP32 (15.3 MB), epoch 7 (val Macro-F1 0.975)
- **Inputs:** 100 random images from the held-out official test split (seed 0), full resolution, bundled with the Space; each comes with the Python ONNX Runtime prediction for comparison
- **Client:** Chrome 156 on Windows, 16 logical CPUs, single-threaded WASM (the page is not cross-origin isolated)

## Functional checks

| Check | Result |
|---|---|
| Page loads and the model initializes | PASS (15.3 MB model fetched in about 5.3 s) |
| Sample thumbnails classify on click | PASS |
| All 100 test images classified without errors | PASS |
| Agreement with the Python ONNX Runtime pipeline ≥ 95 % | **PASS (100 %)** |

## Accuracy on live predictions

| Macro-F1 | Accuracy |
|---|---|
| 0.8494 | 0.870 |

Confusion matrix (rows = true, columns = predicted):

| | NORMAL | PNEUMONIA |
|---|---|---|
| **NORMAL** | 25 | 11 |
| **PNEUMONIA** | 2 | 62 |

## Latency (in-browser model inference, ms)

| P50 | P95 |
|---|---|
| 70 | 82 |

## History

| Deployment | Model | Agreement with Python | Macro-F1 (100 images) |
|---|---|---|---|
| 1 | INT8, epoch 1, canvas resize | 86 % | 0.768 |
| 2 | INT8, epoch 1, Pillow-exact resize | 92 % | 0.767 |
| 3 (current) | FP32, final epoch 7 | **100 %** | **0.849** |

## Bugs found by live testing

1. **Tainted canvas.** Images redirect to Hugging Face's CDN (another origin), so `getImageData` threw a SecurityError. Fixed by loading images through `fetch()` as blobs.
2. **Preprocessing mismatch.** Canvas resizing is not Pillow's antialiased bilinear filter. Fixed by porting Pillow's resampler to JavaScript, verified in Node to be within ±1 gray level of Pillow. Input tensors now match Python.
3. **Transient CDN errors.** One failed request aborted the run. Fixed with fetch retries and exponential backoff.
4. **INT8 kernel divergence.** With identical inputs, the browser and desktop INT8 models still disagreed on 8 % of images, because INT8 is far from FP32 on real X-rays (81–90 % agreement). The demo now serves FP32; INT8 needs quantization-aware training.
