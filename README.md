# CropShield training and data tools

Dataset build, training, export, calibration and audit scripts for the
CropShield leaf-disease model. The Flutter app lives in its own repo
(`app/`, github.com/ano-tha-vibecoder/CropShield) and is ignored here.

Not in git: `CropShield Data/` (raw and built datasets), models, TFLite
files, `export/test_probs.npz`, the golden set, and any credentials
(`zipping/client_secrets.json`, `mycreds.txt`).

## Pipeline

1. `python build_dataset.py` — pools every raw source per class, groups
   files that come from the same source photo (shared UUID, identical
   bytes, or a flipped / rotated / channel-swapped copy), and splits whole
   groups 70/15/15 into `CropShield Data/dataset_classification_grouped`.
   `split_manifest.csv` records each file's group and split.
2. `python tools/check_leakage.py --data "CropShield Data/dataset_classification_grouped"`
   — should report ~0% of val/test with a copy in train.
3. Zip and upload (`zipping/zip_and_upload_to_drive.py`), train in Colab
   (`train_model.py`).
4. `tools/export_tflite.py`, then `tools/parity_check.py` (writes
   `export/test_probs.npz` and the golden set).
5. `tools/calibrate.py` — confidence thresholds into
   `export/policy_config.json`; copy to `app/assets/model/`.

`tools/cropshield_common.py` mirrors the app's preprocessing and decision
policy (`app/lib/core/`); change both together.
