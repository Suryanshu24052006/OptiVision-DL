"""Download Chest X-Ray Pneumonia (Kermany et al. 2018, CC BY 4.0) from the public Hugging Face mirror
`hf-vision/chest-xray-pneumonia` (no login), and write ImageFolder splits:

  data/xray/test/   = official test set (624 images, separate patients)
  data/xray/train|val = official train + val, re-split 85/15 *by patient* (the official val has only 16 images)

python src/fetch_xray.py --out data/xray
"""
import argparse
import random
import re
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

BASE = "https://huggingface.co/datasets/hf-vision/chest-xray-pneumonia/resolve/main/data/"
SHARDS = {"train": [f"train-{i:05d}-of-00007.parquet" for i in range(7)],
          "validation": ["validation-00000-of-00001.parquet"], "test": ["test-00000-of-00001.parquet"]}
CLASSES = ["NORMAL", "PNEUMONIA"]
# pneumonia: person123_bacteria_4.jpeg; normal: IM-0115-0001.jpeg and NORMAL2-IM-0115-0001.jpeg
# (NORMAL2-IM-N and IM-N are separate numbering batches, so they are separate patient namespaces)
PATIENT = re.compile(r"NORMAL2-IM-\d+|IM-\d+|person\d+")


def rows(split: str, cache: Path):
    for name in SHARDS[split]:
        f = cache / name
        if not f.exists():
            print("downloading", name); urllib.request.urlretrieve(BASE + name, f)
        for batch in pq.ParquetFile(f).iter_batches(batch_size=64):
            yield from batch.to_pylist()


def patient(fname: str) -> str:
    m = PATIENT.search(fname)
    return m.group(0) if m else fname


def write(r: dict, out: Path) -> None:
    d = out / CLASSES[r["label"]]; d.mkdir(parents=True, exist_ok=True)
    (d / Path(r["image"]["path"]).name).write_bytes(r["image"]["bytes"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/xray"); p.add_argument("--cache", default="data/_parquet")
    p.add_argument("--val", type=float, default=0.15); p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    out, cache = Path(a.out), Path(a.cache); cache.mkdir(parents=True, exist_ok=True)

    test_patients = set()
    for r in rows("test", cache):
        write(r, out / "test"); test_patients.add(patient(r["image"]["path"]))

    pool = defaultdict(list)  # (label, patient) -> rows; official train+val, re-split by patient
    for split in ("train", "validation"):
        for r in rows(split, cache):
            pool[(r["label"], patient(r["image"]["path"]))].append(r)
    overlap = {k for k in pool if k[1] in test_patients}
    print(f"patient IDs in both train pool and official test: {len(overlap)} (dropped from train/val to rule out leakage)")

    rng = random.Random(a.seed)
    for label in (0, 1):
        keys = sorted(k for k in pool if k[0] == label and k not in overlap); rng.shuffle(keys)
        n_val = round(len(keys) * a.val)
        for i, k in enumerate(keys):
            for r in pool[k]:
                write(r, out / ("val" if i < n_val else "train"))
    for s in ("train", "val", "test"):
        print(s, {c: len(list((out / s / c).glob("*"))) for c in CLASSES})


if __name__ == "__main__":
    main()
