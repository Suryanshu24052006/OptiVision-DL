"""FP32 PyTorch vs ONNX FP32 / FP16 / INT8: Macro-F1 (full split), file size, P50/P95 latency (batch 1).

python src/bench.py --data data/xray --threads 4            # CPU (edge-like)
python src/bench.py --data data/xray --provider cuda        # needs onnxruntime-gpu
"""
import argparse
import platform
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from common import load_checkpoint
from data import eval_dataset


def latency(fn, x, warmup: int = 20, runs: int = 200):
    for _ in range(warmup):
        fn(x)
    ts = []
    for _ in range(runs):
        t = time.perf_counter(); fn(x); ts.append((time.perf_counter() - t) * 1e3)
    return np.percentile(ts, 50), np.percentile(ts, 95)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="models/best.pt"); p.add_argument("--onnx-dir", default="models")
    p.add_argument("--data", required=True); p.add_argument("--split", default="test")
    p.add_argument("--threads", type=int, default=4); p.add_argument("--provider", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--runs", type=int, default=200); p.add_argument("--out", default="results/benchmark.md")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    dev = "cuda" if a.provider == "cuda" else "cpu"
    model, _ = load_checkpoint(a.ckpt, dev)

    def torch_run(x):
        with torch.inference_mode():
            return model(torch.from_numpy(x).to(dev)).cpu().numpy()  # .cpu() also syncs CUDA

    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if dev == "cuda" else ["CPUExecutionProvider"]

    def ort_run(path):
        s = ort.InferenceSession(str(path), so, providers=prov)
        return lambda x: s.run(None, {"input": x})[0]

    mb = lambda f: Path(f).stat().st_size / 2**20
    runners = [("PyTorch FP32", torch_run, mb(a.ckpt))]
    for tag in ("fp32", "fp16", "int8"):
        f = Path(a.onnx_dir) / f"model_{tag}.onnx"
        if f.exists():
            runners.append((f"ONNX {tag.upper()}", ort_run(f), mb(f)))

    ds = eval_dataset(a.data, a.split)
    y, x1 = np.array(ds.targets), ds[0][0][None].numpy()
    hw = torch.cuda.get_device_name() if dev == "cuda" else (platform.processor() or platform.machine())
    lines = [f"Split `{a.split}` (n={len(ds)}) | {a.provider.upper()} {hw} | threads={a.threads} | batch=1, {a.runs} runs | "
             f"torch {torch.__version__}, onnxruntime {ort.__version__}", "",
             "| Model | Macro-F1 | Size (MB) | P50 (ms) | P95 (ms) |", "|---|---|---|---|---|"]
    for name, fn, size in runners:
        preds = np.concatenate([fn(xb.numpy()).argmax(1) for xb, _ in DataLoader(ds, batch_size=32)])
        p50, p95 = latency(fn, x1, runs=a.runs)
        lines.append(f"| {name} | {f1_score(y, preds, average='macro'):.4f} | {size:.2f} | {p50:.2f} | {p95:.2f} |")
        print(lines[-1])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
