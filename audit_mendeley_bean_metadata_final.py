"""
audit_mendeley_bean_metadata_final.py

Finalized pre-merge audit for the Mendeley "High-Resolution Dataset of
Common Bean Leaf Diseases in Bangladesh" (DOI 10.17632/89c9r5m2gx.1),
using the dataset's own published metadata files:

  - dataset_specifications.csv  (per-image: class, filename, filepath,
    file_size_mb, width, height, megapixels, aspect_ratio, mode,
    sharpness_score, image_hash, size_category)
  - comprehensive_statistics.csv (per-class pre-aggregated summary)

Confirmed class labels (NOT what the dataset description implied):
  "Angular Leaf Spot", "Anthracnose", "Fresh Leaf", "Mosaic Virus", "Rust"
  -- the healthy class is "Fresh Leaf", not "Healthy".

FINDINGS FROM THIS RUN (Sep 2026) -- kept here as a record, not just code:

1. Sharpness confound, large and REVERSED vs. CropShield's existing bean
   confound. Existing CropShield data: healthy images measurably
   SHARPER than diseased (Cohen's d=0.60). This new dataset: Fresh Leaf
   (healthy) is the BLURRIEST class, by a larger margin:
     Fresh Leaf vs Rust:               d = -1.319
     Fresh Leaf vs Mosaic Virus:       d = -1.166
     Fresh Leaf vs Angular Leaf Spot:  d = -1.155
     Fresh Leaf vs Anthracnose:        d = -0.816
   All large effects (d > 0.8). Merging must be followed by a post-hoc,
   source-sliced error check -- see prepare_mendeley_bean_data.py's
   provenance tagging.

2. Resolution/megapixel variance is ~0 for Rust (std=0.0000) and very low
   for Mosaic Virus (std=0.117), vs. 0.59-0.73 for the other three
   classes -- i.e. Rust was almost certainly captured in a single session
   with fixed camera settings, no variation. Filenames confirm single-day
   capture per class (e.g. all Rust files timestamped 2025-12-30). Class
   label is confounded with capture session for at least these two
   classes -- any subtle session-specific artifact (compression, sensor
   noise, white balance) is statistically inseparable from class here.

3. No duplicate image hashes found -- not a data-leakage/duplication risk.

4. Practical implication: recommend adding mild Gaussian blur / sharpness
   jitter augmentation before retraining with this data merged in, since
   the existing augmentation stack (RandomFlip + RandomRotation(0.10) +
   RandomContrast(0.15) + RandomBrightness(0.10)) has nothing that
   touches sharpness, and sharpness is now a confirmed confound axis.
"""

import math
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# CONFIG -- update these two paths to wherever you've placed the metadata
# files locally (they don't need to sit next to the image folders).
# ---------------------------------------------------------------------------
SPECS_CSV = Path("dataset_specifications.csv")
STATS_CSV = Path("comprehensive_statistics.csv")

CLASS_COLUMN = "class"
SHARPNESS_COLUMN = "sharpness_score"
CONFIRMED_CLASSES = [
    "Angular Leaf Spot", "Anthracnose", "Fresh Leaf", "Mosaic Virus", "Rust",
]
HEALTHY_CLASS = "Fresh Leaf"
FLAG_THRESHOLD_D = 0.8  # Cohen's d above this = flagged as a large confound


def cohens_d(m1: float, s1: float, n1: int, m2: float, s2: float, n2: int) -> float:
    pooled = math.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2))
    return (m1 - m2) / pooled


def run_audit(specs_path: Path = SPECS_CSV, stats_path: Path = STATS_CSV) -> None:
    df = pd.read_csv(specs_path)
    assert CLASS_COLUMN in df.columns, f"Unexpected columns: {list(df.columns)}"
    present = set(df[CLASS_COLUMN].unique())
    missing = set(CONFIRMED_CLASSES) - present
    extra = present - set(CONFIRMED_CLASSES)
    if missing or extra:
        print(f"WARNING: class mismatch. Missing: {missing}, unexpected: {extra}")

    print("=== Row counts per class ===")
    print(df[CLASS_COLUMN].value_counts())

    print("\n=== Sharpness per class ===")
    sharp = df.groupby(CLASS_COLUMN)[SHARPNESS_COLUMN].agg(["mean", "std", "count"])
    print(sharp)

    if HEALTHY_CLASS in sharp.index:
        healthy = sharp.loc[HEALTHY_CLASS]
        print(f"\n=== Cohen's d: {HEALTHY_CLASS} vs each disease class (sharpness) ===")
        for cls in sharp.index:
            if cls == HEALTHY_CLASS:
                continue
            row = sharp.loc[cls]
            d = cohens_d(healthy["mean"], healthy["std"], healthy["count"],
                         row["mean"], row["std"], row["count"])
            flag = "  <-- LARGE CONFOUND" if abs(d) >= FLAG_THRESHOLD_D else ""
            print(f"  {HEALTHY_CLASS} vs {cls}: d = {d:.3f}{flag}")

    print("\n=== Resolution (megapixel) variance per class -- near-zero = single capture session ===")
    res = df.groupby(CLASS_COLUMN)["megapixels"].agg(["mean", "std"])
    print(res)
    for cls, row in res.iterrows():
        if row["std"] < 0.2:
            print(f"  WARNING: {cls} has near-zero resolution variance (std={row['std']:.4f}) "
                  "-- likely single session/camera setting, class confounded with capture batch.")

    print("\n=== Duplicate image check ===")
    if "image_hash" in df.columns:
        dupes = df["image_hash"].duplicated().sum()
        print(f"Duplicate hashes: {dupes}")

    if stats_path.exists():
        print("\n=== Published per-class summary (comprehensive_statistics.csv) ===")
        stats = pd.read_csv(stats_path)
        print(stats.set_index("Class")[["Count", "Avg_Brightness", "Avg_Noise_Level", "Avg_Contrast"]])
        print(
            "\nNote: brightness/noise/contrast have no per-image std available "
            "in this file, so Cohen's d can't be computed for them the way it "
            "was for sharpness -- direction only, not magnitude."
        )


if __name__ == "__main__":
    run_audit()
