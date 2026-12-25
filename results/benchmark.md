# Benchmark: final model on the official test set

EfficientNet-B0, epoch 7 (best val Macro-F1 0.975). Produced by `python src/bench.py --data data/xray --threads 4 --runs 100`.

Split `test` (n=624) | CPU Intel64 Family 6 Model 183 Stepping 1, GenuineIntel | threads=4 | batch=1, 100 runs | torch 2.16.0+cpu, onnxruntime 1.32.0

| Model | Macro-F1 | Size (MB) | P50 (ms) | P95 (ms) |
|---|---|---|---|---|
| PyTorch FP32 | 0.8907 | 15.56 | 23.17 | 29.74 |
| ONNX FP32 | 0.8907 | 15.27 | 7.54 | 9.73 |
| ONNX FP16 | 0.8888 | 7.68 | 5.80 | 7.13 |
| ONNX INT8 | 0.8556 | 4.59 | 7.52 | 10.95 |

Top-1 agreement with FP32 on 256 random val images: FP16 100 %, INT8 90.2 % (below the 98 % shipping bar).

## Quantization-aware model (src/qat.py, 2 epochs, `--quant-ops conv`)

| Model | Macro-F1 | Size (MB) | P50 (ms) | P95 (ms) |
|---|---|---|---|---|
| PyTorch FP32 | 0.9104 | 15.55 | 15.81 | 18.14 |
| ONNX FP32 | 0.9104 | 15.27 | 5.71 | 6.14 |
| ONNX FP16 | 0.9102 | 7.68 | 5.73 | 6.22 |
| ONNX INT8 | 0.9000 | 4.46 | 12.98 | 13.53 |

All rows use the QAT checkpoint (FP32 rows: fake quantization switched off). QAT INT8 agrees with the original FP32 model on 98.2 % of val images and 94.4 % of test images. Its CPU latency is higher because conv outputs stay FP32, so ONNX Runtime dequantizes weights instead of fusing integer kernels. Latencies in this table and the one above come from different runs and machine load; compare within a table.
