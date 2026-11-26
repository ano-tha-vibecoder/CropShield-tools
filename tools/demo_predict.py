"""Run the final CropShield model on a handful of test images and write a
small visual report: per-image thumbnail, predicted class, confidence.

Uses reference_preprocess() (gallery path) so the inputs match what the
app feeds the model. Confidence is the raw softmax top-1, no temperature
or crop masking.

Usage:
  python tools/demo_predict.py                       # default sample, seed 42
  python tools/demo_predict.py img1.jpg img2.jpg ... # explicit images
"""

import argparse
import csv
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cropshield_common as cc  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", cc.RUN_NAME)
TEST_DIR = os.path.join(ROOT, "CropShield Data", "dataset_classification", "test")
OUT_DIR = os.path.join(ROOT, "docs", "demo_predictions")

# Spread across crops, weighted toward the bean_rust / angular_leaf_spot
# confusion pair the model card calls out.
DEFAULT_SAMPLE = [
    ("bean_rust", 2),
    ("bean_angular_leaf_spot", 1),
    ("bean_healthy", 1),
    ("maize_rust", 1),
    ("maize_streak_virus", 1),
    ("potato_late_blight", 1),
    ("tomato_early_blight", 1),
]


def pick_default(seed):
    rng = random.Random(seed)
    picks = []
    for cls, n in DEFAULT_SAMPLE:
        d = os.path.join(TEST_DIR, cls)
        files = sorted(f for f in os.listdir(d)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for fn in rng.sample(files, n):
            picks.append((os.path.join(d, fn), cls))
    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="*")
    ap.add_argument("--model", default=os.path.join(MODEL_DIR, "cropshield_model_final.keras"))
    ap.add_argument("--manifest", default=os.path.join(MODEL_DIR, "run_manifest.txt"))
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import tensorflow as tf
    from PIL import Image, ImageDraw, ImageFont

    labels = cc.read_class_names(args.manifest)
    model = tf.keras.models.load_model(args.model, custom_objects=cc.register_custom_objects(),
                                       compile=False)
    in_shape = tuple(model.input_shape[1:3])
    assert in_shape == (cc.IMG_SIZE, cc.IMG_SIZE), f"model expects {in_shape}, not 128x128"

    if args.images:
        items = [(p, os.path.basename(os.path.dirname(os.path.abspath(p)))) for p in args.images]
    else:
        items = pick_default(args.seed)

    batch = np.stack([cc.reference_preprocess(cc.load_rgb(p)) for p, _ in items])
    probs = model.predict(batch, verbose=0)
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-3):  # logits head
        probs = tf.nn.softmax(probs).numpy()

    thumbs_dir = os.path.join(args.out, "thumbs")
    os.makedirs(thumbs_dir, exist_ok=True)
    rows = []
    for i, ((path, true_cls), p) in enumerate(zip(items, probs), 1):
        order = np.argsort(-p)
        pred, conf = labels[order[0]], float(p[order[0]])
        top3 = [(labels[j], float(p[j])) for j in order[:3]]
        thumb_name = f"{i:02d}_{true_cls}.jpg"
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((256, 256))
            im.save(os.path.join(thumbs_dir, thumb_name), quality=90)
        rows.append({
            "idx": i, "image": os.path.relpath(path, ROOT).replace("\\", "/"),
            "true_class": true_cls, "predicted_class": pred, "confidence": conf,
            "correct": pred == true_cls,
            "top3": "; ".join(f"{l} {q:.3f}" for l, q in top3),
            "thumb": f"thumbs/{thumb_name}",
        })
        print(f"[{i:02d}] {os.path.basename(path):40s} true={true_cls:24s} "
              f"pred={pred:24s} conf={conf:.3f} {'OK' if pred == true_cls else 'MISS'}")

    with open(os.path.join(args.out, "demo_predictions.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Contact sheet: thumbnail + true / predicted / confidence under each.
    cell_w, img_h, text_h, cols = 260, 260, 66, 4
    n_rows = (len(rows) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell_w, n_rows * (img_h + text_h)), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    for k, r in enumerate(rows):
        x, y = (k % cols) * cell_w, (k // cols) * (img_h + text_h)
        with Image.open(os.path.join(args.out, r["thumb"])) as t:
            sheet.paste(t, (x + (cell_w - t.width) // 2, y + 2 + (256 - t.height) // 2))
        colour = (0, 120, 0) if r["correct"] else (190, 0, 0)
        draw.text((x + 6, y + img_h + 2), f"#{r['idx']} true: {r['true_class']}", fill="black", font=font)
        draw.text((x + 6, y + img_h + 20), f"pred: {r['predicted_class']}", fill=colour, font=font)
        draw.text((x + 6, y + img_h + 38), f"conf: {r['confidence'] * 100:.1f}%", fill=colour, font=font)
    sheet.save(os.path.join(args.out, "demo_predictions_sheet.png"))

    correct = sum(r["correct"] for r in rows)
    with open(os.path.join(args.out, "demo_predictions.md"), "w", encoding="utf-8") as f:
        f.write(f"# CropShield demo predictions\n\n")
        f.write(f"- Model: `models/{cc.RUN_NAME}/cropshield_model_final.keras` "
                f"(Drive: CropShield/models/{cc.RUN_NAME})\n")
        f.write(f"- Preprocessing: `reference_preprocess` gallery path (area downscale to "
                f"{cc.TRAIN_MAX_DIM}px, bilinear to {cc.IMG_SIZE}px)\n")
        f.write(f"- Confidence: raw softmax top-1 (no temperature scaling, no crop masking)\n")
        f.write(f"- Images: held-out test split, sampled with seed {args.seed}\n")
        f.write(f"- Result: {correct}/{len(rows)} correct\n\n")
        f.write("| # | Input | True class | Predicted class | Confidence | Top-3 |\n")
        f.write("|---|---|---|---|---|---|\n")
        for r in rows:
            mark = "✅" if r["correct"] else "❌"
            f.write(f"| {r['idx']} | ![]({r['thumb']}) | {r['true_class']} | "
                    f"{mark} {r['predicted_class']} | {r['confidence'] * 100:.1f}% | {r['top3']} |\n")
    print(f"\n{correct}/{len(rows)} correct. Wrote {args.out}")


if __name__ == "__main__":
    main()
