import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]


@pytest.fixture(scope="session")
def tiny_dataset(tmp_path_factory):
    """8 random RGB images per class in ImageFolder layout for every split."""
    root, rng = tmp_path_factory.mktemp("data"), np.random.default_rng(0)
    for split in ("train", "val", "test"):
        for cls in ("defect", "normal"):
            d = root / split / cls; d.mkdir(parents=True)
            for i in range(8):
                Image.fromarray(rng.integers(0, 255, (64, 80, 3), dtype=np.uint8)).save(d / f"{cls}_{i}.png")
    return root
