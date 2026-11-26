"""Export the 128px checkpoint to TFLite (spec section 3). Run on Colab.

    python tools/export_tflite.py \
        --checkpoint models/23class_128px_fullaug_beanmerge_v1/cropshield_model_final.keras \
        --manifest   outputs/23class_128px_fullaug_beanmerge_v1/run_manifest.txt \
        --data       "CropShield Data/dataset_classification" \
        --out        export/

Writes to --out:
  cropshield_fp32.tflite, cropshield_fp16.tflite, cropshield_int8.tflite
  labels.txt        (CLASS_NAMES order, 23 lines)
  model_meta.json   (model_version, input size, variant list)

All three variants take float32 [1,128,128,3] raw 0-255 RGB and return
float32 [1,23] softmax. The INT8 variant quantises internally but keeps
float I/O, so the app code is identical for every variant.
"""

import argparse
import datetime
import json
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cropshield_common as cc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--data", required=True, help="dataset_classification root (train/val/test)")
    ap.add_argument("--out", default="export")
    ap.add_argument("--rep-images", type=int, default=300)
    ap.add_argument("--max-prob-gap", type=float, default=0.05,
                    help="max |p_checkpoint - p_rebuilt| on the sanity batch. The 128px "
                         "beanmerge_v1 checkpoint computes in mixed_float16, so its gap "
                         "vs the float32 rebuild reaches ~0.12 on near-tie images even "
                         "though full-test accuracy matches (95.28%% vs 95.24%%, 99.65%% "
                         "agreement, n=8577; checked 2026-10-14). Use 0.15 for it.")
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    # Rule 2: float32 policy BEFORE anything is built or loaded.
    tf.keras.mixed_precision.set_global_policy("float32")
    os.makedirs(args.out, exist_ok=True)

    class_names = cc.read_class_names(args.manifest)
    train_dirs = sorted(d for d in os.listdir(os.path.join(args.data, "train"))
                        if os.path.isdir(os.path.join(args.data, "train", d)))
    assert train_dirs == class_names, "manifest CLASS_NAMES != train folder order"

    # ---- load the training checkpoint --------------------------------
    src = tf.keras.models.load_model(
        args.checkpoint, custom_objects=cc.register_custom_objects(), compile=False)
    src_backbone = max((l for l in src.layers if isinstance(l, tf.keras.Model)),
                       key=lambda l: len(l.layers))
    assert len(src_backbone.layers) > 20, "could not find the MobileNetV2 backbone"
    src_dense = [l for l in src.layers if isinstance(l, layers.Dense)][-1]

    # ---- Rule 1: rebuild an inference-only graph ---------------------
    inputs = tf.keras.Input(shape=(cc.IMG_SIZE, cc.IMG_SIZE, 3), dtype="float32", name="image")
    x = preprocess_input(inputs)  # Rule 3: normalisation lives in the model
    backbone = MobileNetV2(input_shape=(cc.IMG_SIZE, cc.IMG_SIZE, 3),
                           include_top=False, weights=None, alpha=0.75)
    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(len(class_names), activation="softmax", name="probs")(x)
    model = Model(inputs, outputs, name="cropshield_inference")

    backbone.set_weights([np.asarray(w, dtype=np.float32) for w in src_backbone.get_weights()])
    model.get_layer("probs").set_weights(
        [np.asarray(w, dtype=np.float32) for w in src_dense.get_weights()])

    # ---- sanity: rebuilt model == checkpoint on real test images -----
    test = cc.list_images(os.path.join(args.data, "test"))
    random.Random(0).shuffle(test)
    batch = np.stack([cc.reference_preprocess(cc.load_rgb(p)) for p, _ in test[:64]])
    a = src(batch, training=False).numpy().astype(np.float64)
    b = model(batch, training=False).numpy().astype(np.float64)
    agree = float(np.mean(a.argmax(1) == b.argmax(1)))
    gap = float(np.abs(a - b).max())
    print(f"rebuilt vs checkpoint: top-1 agreement {agree:.4f}, max prob gap {gap:.4f}")
    # The checkpoint may compute in float16 on Colab; small gaps are expected.
    assert agree >= 0.98 and gap < args.max_prob_gap, "rebuilt model does not match the checkpoint"

    # ---- convert via SavedModel --------------------------------------
    saved_dir = os.path.join(args.out, "saved_model")
    if hasattr(model, "export"):
        model.export(saved_dir)
    else:
        tf.saved_model.save(model, saved_dir)

    def converter():
        return tf.lite.TFLiteConverter.from_saved_model(saved_dir)

    variants = {}

    c = converter()
    variants["fp32"] = c.convert()

    c = converter()
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.target_spec.supported_types = [tf.float16]
    variants["fp16"] = c.convert()

    train = cc.list_images(os.path.join(args.data, "train"))
    random.Random(1).shuffle(train)
    rep = train[:args.rep_images]

    def representative():
        for p, _ in rep:
            yield [cc.reference_preprocess(cc.load_rgb(p))[None].astype(np.float32)]

    c = converter()
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = representative
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.float32
    c.inference_output_type = tf.float32
    variants["int8"] = c.convert()

    for name, blob in variants.items():
        path = os.path.join(args.out, f"cropshield_{name}.tflite")
        with open(path, "wb") as f:
            f.write(blob)
        print(f"{path}: {len(blob) / 1e6:.2f} MB")

    # ---- Rule 4 and 5: labels and version ----------------------------
    with open(os.path.join(args.out, "labels.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(class_names) + "\n")

    version = f"{cc.RUN_NAME}_{datetime.date.today():%Y%m%d}"
    meta = {
        "model_version": version,
        "input_size": cc.IMG_SIZE,
        "input": "float32 RGB 0-255, NHWC [1,128,128,3]; normalisation is inside the model",
        "num_classes": len(class_names),
        "variants": {k: f"cropshield_{k}.tflite" for k in variants},
    }
    with open(os.path.join(args.out, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"model_version = {version}")
    print("Next: python tools/parity_check.py --export", args.out, "--data", args.data)


if __name__ == "__main__":
    main()
