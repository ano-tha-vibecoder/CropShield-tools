"""Parity and quantisation acceptance checks (spec sections 3 and 8). Run on Colab.

    python tools/parity_check.py --export export/ --data "CropShield Data/dataset_classification"

Checks, in order:
  1. numpy reference preprocessing == tf.image.resize bilinear (the training loader)
  2. SavedModel (Keras) vs FP32 TFLite on 500 test images: >= 99% top-1, max gap < 0.02
  3. Per-class test recall for FP32 / FP16 / INT8 and the section 3 acceptance rules
  4. Diseased-called-healthy rate per crop (raw top-1, before the decision policy)
Then writes the on-device golden set: export/golden/ (200 images + golden_expected.csv).
Report: export/parity_report.txt
"""

import argparse
import csv
import os
import random
import shutil
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cropshield_common as cc  # noqa: E402

VARIANTS = ["fp32", "fp16", "int8"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="export")
    ap.add_argument("--data", required=True)
    ap.add_argument("--golden", type=int, default=200)
    args = ap.parse_args()

    import tensorflow as tf

    lines = []

    def log(s=""):
        print(s)
        lines.append(s)

    labels = [l.strip() for l in open(os.path.join(args.export, "labels.txt"), encoding="utf-8") if l.strip()]
    test = cc.list_images(os.path.join(args.data, "test"))
    rng = random.Random(0)

    # ---- 1. preprocessing reference vs TF ---------------------------
    worst = 0.0
    for p, _ in rng.sample(test, 50):
        rgb = cc.load_rgb(p)
        ours = cc.bilinear_resize(rgb, cc.IMG_SIZE, cc.IMG_SIZE)
        theirs = tf.image.resize(rgb, (cc.IMG_SIZE, cc.IMG_SIZE), method="bilinear").numpy()
        worst = max(worst, float(np.abs(ours - theirs).max()))
    log(f"[1] numpy bilinear vs tf.image.resize: max abs diff {worst:.5f} (need < 0.01)")
    ok1 = worst < 0.01

    # ---- run every variant over the whole test set ------------------
    runners = {v: cc.tflite_runner(os.path.join(args.export, f"cropshield_{v}.tflite")) for v in VARIANTS}
    probs = {v: [] for v in VARIANTS}
    truth = []
    for i, (p, cls) in enumerate(test):
        x = cc.reference_preprocess(cc.load_rgb(p))
        for v in VARIANTS:
            probs[v].append(runners[v](x))
        truth.append(labels.index(cls))
        if i % 1000 == 0:
            print(f"  {i}/{len(test)}")
    probs = {v: np.stack(probs[v]) for v in VARIANTS}
    truth = np.asarray(truth)

    # ---- 2. Keras vs FP32 TFLite ------------------------------------
    loaded = tf.saved_model.load(os.path.join(args.export, "saved_model"))
    serve = getattr(loaded, "serve", None)
    if serve is None:
        sig = loaded.signatures["serving_default"]
        serve = lambda x: list(sig(tf.constant(x)).values())[0]  # noqa: E731
    idx = rng.sample(range(len(test)), min(500, len(test)))
    keras_p = np.concatenate([
        np.asarray(serve(tf.constant(cc.reference_preprocess(cc.load_rgb(test[i][0]))[None])))
        for i in idx])
    tfl_p = probs["fp32"][idx]
    agree = float(np.mean(keras_p.argmax(1) == tfl_p.argmax(1)))
    gap = float(np.abs(keras_p - tfl_p).max())
    ok2 = agree >= 0.99 and gap < 0.02
    log(f"[2] Keras vs FP32 TFLite (500 imgs): top-1 agreement {agree:.4f}, max gap {gap:.4f} -> {'PASS' if ok2 else 'FAIL'}")

    # ---- 3. per-class recall and quantisation acceptance -------------
    def recalls(pr):
        pred = pr.argmax(1)
        return np.array([np.mean(pred[truth == c] == c) if np.any(truth == c) else np.nan
                         for c in range(len(labels))])

    rec = {v: recalls(probs[v]) for v in VARIANTS}
    acc = {v: float(np.mean(probs[v].argmax(1) == truth)) for v in VARIANTS}
    log("")
    log("[3] Test accuracy: " + ", ".join(f"{v} {acc[v]:.4f}" for v in VARIANTS))
    log(f"{'class':34s}" + "".join(f"{v:>8s}" for v in VARIANTS))
    for c, name in enumerate(labels):
        log(f"{name:34s}" + "".join(f"{rec[v][c] * 100:8.2f}" for v in VARIANTS))

    fp16_agree = float(np.mean(probs["fp16"].argmax(1) == probs["fp32"].argmax(1)))
    ok_fp16 = fp16_agree >= 0.995
    log(f"FP16 top-1 agreement with FP32: {fp16_agree:.4f} (need >= 0.995) -> {'ACCEPT' if ok_fp16 else 'REJECT'}")

    drops = (rec["fp32"] - rec["int8"]) * 100
    bean = [labels.index("bean_rust"), labels.index("bean_angular_leaf_spot")]
    ok_int8 = bool(np.nanmax(drops) <= 1.5 and max(drops[b] for b in bean) <= 1.0)
    log(f"INT8 worst class recall drop {np.nanmax(drops):.2f} pts ({labels[int(np.nanargmax(drops))]}); "
        f"bean drops {drops[bean[0]]:.2f} / {drops[bean[1]]:.2f} -> {'ACCEPT' if ok_int8 else 'REJECT'}")
    pick = "int8" if ok_int8 else ("fp16" if ok_fp16 else "fp32")
    log(f"Ship variant: {pick}  (smallest that passes)")

    # ---- 4. diseased called healthy ---------------------------------
    log("")
    log("[4] Diseased called healthy (raw top-1, whole-model argmax), per crop, shipped variant:")
    pred = probs[pick].argmax(1)
    per_crop = defaultdict(lambda: [0, 0])
    for t, pr in zip(truth, pred):
        tl, pl = labels[t], labels[pr]
        if not cc.is_healthy(tl):
            per_crop[cc.crop_of(tl)][1] += 1
            if cc.is_healthy(pl) and cc.crop_of(pl) == cc.crop_of(tl):
                per_crop[cc.crop_of(tl)][0] += 1
    for crop, (bad, n) in sorted(per_crop.items()):
        log(f"  {crop:12s} {bad}/{n} = {bad / max(n, 1) * 100:.2f}%")

    # ---- golden set for on-device parity -----------------------------
    gdir = os.path.join(args.export, "golden")
    shutil.rmtree(gdir, ignore_errors=True)
    os.makedirs(gdir)
    by_class = defaultdict(list)
    for i, (_, cls) in enumerate(test):
        by_class[cls].append(i)
    per = max(1, args.golden // len(by_class))
    chosen = []
    for cls in sorted(by_class):
        chosen += rng.sample(by_class[cls], min(per, len(by_class[cls])))
    with open(os.path.join(gdir, "golden_expected.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true_label"] + [f"{v}_{k}" for v in VARIANTS for k in ("top1", "p")])
        for i in chosen:
            src, cls = test[i]
            name = f"{cls}__{os.path.basename(src)}"
            shutil.copy(src, os.path.join(gdir, name))
            row = [name, cls]
            for v in VARIANTS:
                row += [labels[int(probs[v][i].argmax())], f"{probs[v][i].max():.5f}"]
            w.writerow(row)
    log(f"\nGolden set: {len(chosen)} images in {gdir}")
    log("Push to the phone: adb push export/golden /sdcard/Android/data/zw.cropshield.cropshield/files/golden")

    np.savez_compressed(os.path.join(args.export, "test_probs.npz"),
                        truth=truth, labels=np.array(labels), **{v: probs[v] for v in VARIANTS})

    with open(os.path.join(args.export, "parity_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    if not (ok1 and ok2):
        sys.exit("Parity FAILED - do not ship this export.")


if __name__ == "__main__":
    main()
