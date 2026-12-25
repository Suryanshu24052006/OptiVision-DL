"""best.pt -> ONNX FP32 -> FP16 and static INT8 (QDQ, per-channel weights).

INT8 follows Jacob et al. 2018: real = scale * (q - zero_point); weights int8 per output channel,
activations uint8 per tensor, ranges from calibration images (train split, never test).
Percentile calibration (clip at 99.999%) is the default: plain MinMax let rare activation outliers
stretch the range and dropped EfficientNet top-1 agreement with FP32 to ~65% in our tests.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.float16 import convert_float_to_float16

from common import IMG, load_checkpoint
from data import eval_dataset


class Calib(CalibrationDataReader):
    def __init__(self, ds, n: int):
        idx = np.random.default_rng(0).permutation(len(ds))[:n]
        self.it = iter([{"input": ds[int(i)][0][None].numpy()} for i in idx])

    def get_next(self):
        return next(self.it, None)


def export(model, path: Path) -> None:
    kw = dict(input_names=["input"], output_names=["logits"], opset_version=17,
              dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
    x = torch.randn(1, 3, IMG, IMG)
    try:
        torch.onnx.export(model, x, str(path), dynamo=False, **kw)  # TorchScript exporter: stable for CNNs
    except TypeError:  # torch < 2.5 has no `dynamo` kwarg
        torch.onnx.export(model, x, str(path), **kw)
    onnx.checker.check_model(str(path))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="models/best.pt"); p.add_argument("--data", required=True)
    p.add_argument("--out", default="models"); p.add_argument("--calib", type=int, default=256)
    p.add_argument("--calib-method", choices=["percentile", "minmax", "entropy"], default="percentile")
    p.add_argument("--quant-ops", choices=["all", "conv"], default="all",
                   help="conv: quantize only Conv/Gemm weights and inputs; SE gates, residual adds and conv outputs stay FP32")
    a = p.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model, classes = load_checkpoint(a.ckpt)
    fp32, pre, fp16, int8 = (out / f"model_{s}.onnx" for s in ("fp32", "fp32_pre", "fp16", "int8"))

    export(model, fp32)
    onnx.save(convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(fp16))  # fp32 in/out
    quant_pre_process(str(fp32), str(pre))  # shape inference + BN/const folding before quantization
    methods = {"percentile": CalibrationMethod.Percentile, "minmax": CalibrationMethod.MinMax,
               "entropy": CalibrationMethod.Entropy}

    def quantize(method: str) -> None:
        quantize_static(str(pre), str(int8), Calib(eval_dataset(a.data, "train"), a.calib),
                        quant_format=QuantFormat.QDQ, per_channel=True, calibrate_method=methods[method],
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        **({"op_types_to_quantize": ["Conv", "Gemm"],
                            "extra_options": {"OpTypesToExcludeOutputQuantization": ["Conv", "Gemm"]}}
                           if a.quant_ops == "conv" else {}))

    try:
        quantize(a.calib_method)
    except ValueError as err:  # histogram methods fail on constant activations (e.g. dead channels)
        print(f"{a.calib_method} calibration failed ({err}); falling back to minmax")
        quantize("minmax")
    pre.unlink(missing_ok=True)
    (out / "labels.json").write_text(json.dumps(classes))

    # Parity on a random sample of real val images (both classes): noise inputs, or the first N files of a
    # class-sorted folder, give misleadingly perfect agreement.
    val = eval_dataset(a.data, "val")
    idx = np.random.default_rng(0).permutation(len(val))[:256]
    x = torch.stack([val[int(i)][0] for i in idx])
    with torch.no_grad():
        ref = model(x).numpy()
    for path in (fp32, fp16, int8):
        y = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
        agree = (y.argmax(1) == ref.argmax(1)).mean()
        print(f"{path.name:16s} {path.stat().st_size / 2**20:6.2f} MB | top-1 agreement with torch {agree:6.1%} "
              f"| max|dlogit| {np.abs(y - ref).max():.4f}")
        if path == int8 and agree < 0.98:
            print(f"WARNING: INT8 agrees with FP32 on only {agree:.1%} of val images; try --calib-method minmax/entropy, "
                  "more --calib images, or quantization-aware training before shipping INT8.")


if __name__ == "__main__":
    main()
