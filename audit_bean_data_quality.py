"""
audit_bean_data_quality.py

Tests H2 (source-level quality gap) quantitatively -- no manual review
needed. Does NOT test H1 (visual ambiguity) or H3 (label noise); those
need the manual blinded audit described alongside this script.

H2: beans came from a separate dataset than PlantVillage (which supplies
tomato/potato/pepper/maize). If that source differs systematically in
resolution, blur, or lighting, ALL THREE bean classes would be harder to
separate from each other regardless of symptom severity -- not just at
the disease/healthy boundary.

What this does:
  1. Samples images from the 3 bean classes and a PlantVillage-sourced
     comparison crop (tomato, chosen for its near-perfect recall on
     tomato_healthy / tomato_yellow_leaf_curl_virus -- a reasonable
     "known-good" baseline).
  2. Computes objective per-image stats: resolution, brightness,
     contrast, a blur metric (Laplacian variance -- lower means
     blurrier), file size.
  3. Prints group-level summary stats and writes per-image data to CSV
     for closer inspection.

Run locally on Windows -- this is pure image I/O, no GPU needed, no
reason to go through Colab for it.
"""

import os
import csv
import random
import statistics
import numpy as np
from PIL import Image
from scipy.ndimage import laplace

DATASET_PATH = r"C:\Users\Certified_loner\Desktop\projects\CropShield\CropShield Data\dataset_classification"
TRAIN_DIR = os.path.join(DATASET_PATH, "train")

BEAN_CLASSES = ["bean_angular_leaf_spot", "bean_healthy", "bean_rust"]
COMPARISON_CLASSES = ["tomato_healthy", "tomato_yellow_leaf_curl_virus", "tomato_bacterial_spot"]

SAMPLE_PER_CLASS = 150  # cap -- a distribution comparison doesn't need the full population
SEED = 42

METRICS = ["width", "height", "brightness", "contrast", "blur_variance", "file_size_kb"]


def image_stats(path):
    with Image.open(path) as img:
        img = img.convert("RGB")
        w, h = img.size
        arr = np.asarray(img, dtype=np.float32)
        gray = arr.mean(axis=2)
        blur_variance = float(laplace(gray).var())  # lower = blurrier
    return {
        "width": w,
        "height": h,
        "brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "blur_variance": blur_variance,
        "file_size_kb": os.path.getsize(path) / 1024,
    }


def collect_stats(class_names, group_label_fn, sample_per_class, rng):
    rows = []
    for cls in class_names:
        cls_dir = os.path.join(TRAIN_DIR, cls)
        if not os.path.isdir(cls_dir):
            print(f"WARNING: {cls_dir} not found, skipping")
            continue
        files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if not files:
            print(f"WARNING: no images found in {cls_dir}, skipping")
            continue
        sample = rng.sample(files, min(sample_per_class, len(files)))
        for fname in sample:
            path = os.path.join(cls_dir, fname)
            try:
                stats = image_stats(path)
            except Exception as e:
                print(f"  couldn't read {path}: {e}")
                continue
            stats.update({"class": cls, "group": group_label_fn(cls), "filename": fname})
            rows.append(stats)
        print(f"  {cls}: sampled {len(sample)} images")
    return rows


def summarize(rows, group_key="group"):
    groups = {}
    for row in rows:
        groups.setdefault(row[group_key], []).append(row)

    print(f"\n{'metric':16s} {'group':12s} {'n':>5s} {'mean':>10s} {'stdev':>10s} {'min':>10s} {'max':>10s}")
    print("-" * 78)
    for m in METRICS:
        for group_name, group_rows in groups.items():
            values = [r[m] for r in group_rows]
            print(f"{m:16s} {group_name:12s} {len(values):5d} {statistics.mean(values):10.2f} "
                  f"{statistics.stdev(values):10.2f} {min(values):10.2f} {max(values):10.2f}")
        print()


def main():
    rng = random.Random(SEED)

    print("=" * 78)
    print("H2 TEST: bean images vs. PlantVillage-sourced comparison images")
    print("=" * 78)
    rows = collect_stats(
        BEAN_CLASSES + COMPARISON_CLASSES,
        group_label_fn=lambda cls: "bean" if cls in BEAN_CLASSES else "comparison",
        sample_per_class=SAMPLE_PER_CLASS,
        rng=rng,
    )
    if not rows:
        print("No images collected -- check DATASET_PATH / TRAIN_DIR are correct.")
        return

    summarize(rows, group_key="group")

    out_path = os.path.join(DATASET_PATH, "bean_quality_audit.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Raw per-image stats saved to: {out_path}")
    print(
        "\nOpen this in Excel or pandas and look at the distributions per class, "
        "not just the group means -- a mean difference can hide a bimodal split "
        "(e.g. two of the three bean classes fine, one much worse), which points "
        "at a different fix than a uniform gap across all three."
    )


if __name__ == "__main__":
    main()
