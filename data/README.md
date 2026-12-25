# Data

Every script expects `ImageFolder` layout:

```
data/<dataset>/{train,val,test}/<class_name>/*.png|jpg
```

Suggested public datasets
- **Chest X-Ray Pneumonia** (Kermany et al., Cell 2018, CC BY 4.0): 2 classes, ~3:1 imbalance.
  `python src/fetch_xray.py --out data/xray` downloads it from the public Hugging Face mirror
  `hf-vision/chest-xray-pneumonia` (no login), keeps the official test set, and re-splits train/val by patient
  (the official `val/` has only 16 images).
- **NEU Surface Defect** (6 steel defect classes, 300 images each): `python src/data.py --src raw_neu --dst data/neu`

Data is git-ignored. Check each dataset's license before redistributing anything derived from it.
