# Live deployment test

- **Endpoint:** https://suryanshu1000-optivision-dl.static.hf.space (Hugging Face static Space, ONNX Runtime Web 1.20.1, WASM)
- **Date:** 2026-12-25
- **Model:** EfficientNet-B0 INT8 (4.59 MB), **epoch-1 checkpoint** (val Macro-F1 0.765). This is an early checkpoint deployed to test the full path; it will be replaced by the final model.
- **Inputs:** 100 random images from the held-out official test split (seed 0), full resolution, bundled with the Space
- **Client:** Chrome 156 on Windows, 16 logical CPUs, single-threaded WASM (the page is not cross-origin isolated)

## Functional checks

| Check | Result |
|---|---|
| Page loads and the model initializes | PASS (~2-4 s) |
| Sample thumbnails classify on click | PASS |
| All 100 test images classified without errors | PASS (after the fixes below) |
| Agreement with the Python ONNX Runtime pipeline ≥ 95 % | **FAIL (92 %)**: see the INT8 note |

## Accuracy on live predictions

| Macro-F1 | Accuracy |
|---|---|
| 0.7672 | 0.770 |

Confusion matrix (rows = true, columns = predicted):

| | NORMAL | PNEUMONIA |
|---|---|---|
| **NORMAL** | 33 | 3 |
| **PNEUMONIA** | 20 | 44 |

## Latency (in-browser model inference, ms)

| P50 | P95 |
|---|---|
| 115 | 137 |

## Bugs found by this test

1. **Tainted canvas.** Images redirect to Hugging Face's CDN (another origin), so `getImageData` threw a SecurityError. Fixed by loading images through `fetch()` as blobs.
2. **Preprocessing mismatch.** Canvas resizing is not Pillow's antialiased bilinear filter, which gave 86 % agreement with Python. Fixed by porting Pillow's resampler to JavaScript, verified in Node to be within ±1 gray level of Pillow. Input tensors now match Python (spot-checked sums agree to within 0.5 out of about 50,000).
3. **Transient CDN errors.** One failed request aborted the run. Fixed with fetch retries and exponential backoff.

## INT8 note

With identical inputs, the remaining 8 % disagreement comes from the INT8 model. Its outputs are far from FP32 on real X-rays (81.4 % top-1 agreement with FP32 on the full test set), and the browser and desktop INT8 kernels round those distorted logits differently. FP16 agrees with FP32 on 99.8 % of images. A calibration sweep on the validation set is in progress, with quantization-aware training as the fallback.
