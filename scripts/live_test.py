"""Test a deployed OptiVision-DL endpoint with held-out test images; writes a Markdown report.

python scripts/live_test.py --url https://<user>-optivision-dl.hf.space --data data/xray --n 100
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import requests
from sklearn.metrics import confusion_matrix, f1_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True); p.add_argument("--data", required=True)
    p.add_argument("--n", type=int, default=100); p.add_argument("--out", default="results/live_test.md")
    a = p.parse_args()
    url = a.url.rstrip("/")
    classes = sorted(d.name for d in (Path(a.data) / "test").iterdir() if d.is_dir())
    files = [(f, c) for c in classes for f in sorted((Path(a.data) / "test" / c).glob("*"))]
    random.Random(0).shuffle(files)
    files = files[:a.n]

    checks = []
    h = requests.get(f"{url}/health", timeout=120)
    checks.append(("GET /health returns 200 with class list", h.ok and h.json().get("classes") == classes))
    checks.append(("GET / serves the upload page", requests.get(url, timeout=60).ok))
    bad = requests.post(f"{url}/predict", files={"file": ("x.txt", b"not an image", "text/plain")}, timeout=60)
    checks.append(("POST /predict with a non-image returns 400", bad.status_code == 400))

    y, pred, e2e, model_ms = [], [], [], []
    s = requests.Session()
    for f, c in files:
        t = time.perf_counter()
        r = s.post(f"{url}/predict", files={"file": (f.name, f.read_bytes(), "image/jpeg")}, timeout=60)
        e2e.append((time.perf_counter() - t) * 1e3)
        r.raise_for_status(); j = r.json()
        y.append(c); pred.append(j["label"]); model_ms.append(j["latency_ms"])
    checks.append((f"{len(files)}/{len(files)} predictions returned 200", True))

    f1 = f1_score(y, pred, average="macro"); acc = np.mean(np.array(y) == np.array(pred))
    cm = confusion_matrix(y, pred, labels=classes)
    pct = lambda v, q: np.percentile(v, q)
    lines = [f"# Live deployment test", "", f"Endpoint: {url}  ", f"Date: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}  ",
             f"Inputs: {len(files)} random images from the held-out test split (full resolution, seed 0)", "",
             "## Functional checks", "", "| Check | Result |", "|---|---|"]
    lines += [f"| {n} | {'PASS' if ok else 'FAIL'} |" for n, ok in checks]
    lines += ["", "## Accuracy on live predictions", "", f"| Macro-F1 | Accuracy |", "|---|---|", f"| {f1:.4f} | {acc:.4f} |", "",
              "Confusion matrix (rows = true, columns = predicted):", "", "| | " + " | ".join(classes) + " |",
              "|---" * (len(classes) + 1) + "|"]
    lines += [f"| **{c}** | " + " | ".join(str(v) for v in row) + " |" for c, row in zip(classes, cm)]
    lines += ["", "## Latency (ms)", "", "| | P50 | P95 | Max |", "|---|---|---|---|",
              f"| Model inference (server-side) | {pct(model_ms, 50):.1f} | {pct(model_ms, 95):.1f} | {max(model_ms):.1f} |",
              f"| End-to-end (upload + inference + network) | {pct(e2e, 50):.0f} | {pct(e2e, 95):.0f} | {max(e2e):.0f} |", ""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    if not all(ok for _, ok in checks):
        raise SystemExit("some checks failed")


if __name__ == "__main__":
    main()
