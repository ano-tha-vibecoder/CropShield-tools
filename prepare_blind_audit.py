"""
prepare_blind_audit.py

Builds the blinded review pool for the bean confusion investigation.

Pulls the 4 target misclassification pairs from the test set:
  bean_rust -> bean_healthy
  bean_rust -> bean_angular_leaf_spot
  bean_angular_leaf_spot -> bean_healthy
  bean_angular_leaf_spot -> bean_rust

...combines them with a matched control sample of CORRECTLY classified
bean_rust / bean_angular_leaf_spot images, strips every identifying label,
shuffles, and exports:

  blind_audit/review_0001.jpg, review_0002.jpg, ...   <- anonymized images
  blind_audit/tagging_template.csv                     <- fill this in
  blind_audit/blind_key.csv                            <- DO NOT OPEN YET

Tag every image in tagging_template.csv first. Only run
reveal_and_analyze.py (which reads blind_key.csv) after every row is
filled in -- looking at the key before you're done tagging defeats the
entire point of blinding the review.
"""

import os
import csv
import random
import shutil
import numpy as np
import tensorflow as tf
from PIL import Image

# ---- Config -- adjust RUN_NAME / paths to match your actual setup ----
RUN_NAME = "23class_96px_fullaug_rebuilt_verify"
MODEL_PATH = os.path.join("models", RUN_NAME, "cropshield_model_final.keras")
DATASET_PATH = r"C:\Users\Certified_loner\Desktop\projects\CropShield\CropShield Data\dataset_classification"
TEST_DIR = os.path.join(DATASET_PATH, "test")
IMG_SIZE = (96, 96)

# From run_manifest.txt -- VERIFY this against the manifest actually
# written for RUN_NAME before trusting it. Class order must exactly match
# training, or every single prediction below is silently wrong -- this is
# the same CLASS_NAMES-order risk documented in run_manifest.txt already.
CLASS_NAMES = [
    "bean_angular_leaf_spot", "bean_healthy", "bean_rust", "maize_healthy",
    "maize_leaf_blight_or_spot", "maize_lethal_necrosis", "maize_rust", "maize_streak_virus",
    "pepperbell_bacterial_spot", "pepperbell_healthy", "potato_early_blight", "potato_healthy",
    "potato_late_blight", "tomato_bacterial_spot", "tomato_early_blight", "tomato_healthy",
    "tomato_late_blight", "tomato_leaf_mold", "tomato_mosaic_virus", "tomato_septoria_leaf_spot",
    "tomato_spider_mites", "tomato_target_spot", "tomato_yellow_leaf_curl_virus",
]

DISEASE_CLASSES = ["bean_rust", "bean_angular_leaf_spot"]
BEAN_CLASSES = ["bean_angular_leaf_spot", "bean_healthy", "bean_rust"]

OUTPUT_DIR = "blind_audit"
SEED = 42


def predict_class(model, img_path):
    img = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    pred = model.predict(arr, verbose=0)
    return CLASS_NAMES[int(np.argmax(pred[0]))]


def build_pools(model, predict_fn=predict_class):
    """
    Runs inference over the two disease classes' test images and splits
    them into the misclassified pool (the 4 target confusion pairs) and a
    correctly-classified pool per class (source for the control sample).
    Returns (misclassified, correct_by_class) -- both lists of
    (filepath, true_label, pred_label) tuples.
    """
    misclassified = []
    correct_by_class = {cls: [] for cls in DISEASE_CLASSES}

    for true_cls in DISEASE_CLASSES:
        cls_dir = os.path.join(TEST_DIR, true_cls)
        files = [f for f in os.listdir(cls_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        print(f"Running inference on {len(files)} {true_cls} test images...")
        for i, fname in enumerate(files, 1):
            path = os.path.join(cls_dir, fname)
            pred_cls = predict_fn(model, path)
            if pred_cls == true_cls:
                correct_by_class[true_cls].append((path, true_cls, pred_cls))
            elif pred_cls in BEAN_CLASSES:
                misclassified.append((path, true_cls, pred_cls))
            if i % 100 == 0:
                print(f"  ...{i}/{len(files)}")

    return misclassified, correct_by_class


def sample_control_pool(misclassified, correct_by_class, rng):
    """
    Matched-size control sample: for each disease class, sample as many
    correctly-classified images as there are misclassified images of that
    same true class, so the comparison is apples-to-apples in scale.
    """
    control = []
    for true_cls in DISEASE_CLASSES:
        n_needed = sum(1 for _, t, _ in misclassified if t == true_cls)
        available = correct_by_class[true_cls]
        n_sample = min(n_needed, len(available))
        control.extend(rng.sample(available, n_sample))
    return control


def export_blind_pool(misclassified, control, rng):
    combined = [(*item, "misclassified") for item in misclassified] + \
               [(*item, "control") for item in control]
    rng.shuffle(combined)

    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

    key_rows = []
    for i, (src_path, true_label, pred_label, pool) in enumerate(combined, 1):
        anon_name = f"review_{i:04d}.jpg"
        shutil.copy(src_path, os.path.join(OUTPUT_DIR, anon_name))
        key_rows.append({
            "anon_filename": anon_name,
            "true_label": true_label,
            "predicted_label": pred_label,
            "pool": pool,
        })

    with open(os.path.join(OUTPUT_DIR, "blind_key.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["anon_filename", "true_label", "predicted_label", "pool"])
        writer.writeheader()
        writer.writerows(key_rows)

    # Tagging template -- deliberately contains NO label/pool columns.
    tag_fields = [
        "anon_filename", "severity", "blurry", "poor_lighting",
        "cluttered_background", "bad_framing", "looks_like_different_class", "notes",
    ]
    with open(os.path.join(OUTPUT_DIR, "tagging_template.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tag_fields)
        writer.writeheader()
        for row in key_rows:
            writer.writerow({"anon_filename": row["anon_filename"]})

    return key_rows


def main():
    print(f"Loading model from {MODEL_PATH} ...")
    model = tf.keras.models.load_model(MODEL_PATH)

    misclassified, correct_by_class = build_pools(model)

    print(f"\nMisclassified pool (target confusion pairs): {len(misclassified)}")
    for true_cls in DISEASE_CLASSES:
        for pred_cls in BEAN_CLASSES:
            if pred_cls == true_cls:
                continue
            n = sum(1 for _, t, p in misclassified if t == true_cls and p == pred_cls)
            print(f"  {true_cls} -> {pred_cls}: {n}")

    rng = random.Random(SEED)
    control = sample_control_pool(misclassified, correct_by_class, rng)
    print(f"Control pool (correctly classified, matched sample): {len(control)}")

    key_rows = export_blind_pool(misclassified, control, rng)

    print(f"\n{len(key_rows)} images exported to {OUTPUT_DIR}/, anonymized as review_0001.jpg etc.")
    print(f"Fill in {OUTPUT_DIR}/tagging_template.csv while reviewing the images in that folder.")
    print(f"Do NOT open {OUTPUT_DIR}/blind_key.csv until every row is tagged.")


if __name__ == "__main__":
    main()
