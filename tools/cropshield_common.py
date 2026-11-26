"""Shared pieces for the Phase 2 export / parity / calibration tools.

Everything here must stay in step with the Flutter app:
  - reference_preprocess()  <->  app/lib/core/preprocess.dart
  - decide()                 <->  app/lib/core/decision_policy.dart
If you change one side, change the other and re-run the parity checks.
"""

import ast
import json
import os

import numpy as np

RUN_NAME = "23class_128px_fullaug_beanmerge_v1"
IMG_SIZE = 128
# build_dataset.py downsized every training image to this long side
# (Lanczos). The app reproduces that step with an area downscale before
# the bilinear resize, so a 3000 px phone photo doesn't alias on the
# way down to 128 px.
TRAIN_MAX_DIM = 160

VIRAL_CLASSES = {
    "maize_lethal_necrosis",
    "maize_streak_virus",
    "tomato_yellow_leaf_curl_virus",
    "tomato_mosaic_virus",
}

CONFUSION_PAIRS = [("bean_rust", "bean_angular_leaf_spot")]


# =====================================================================
# Labels
# =====================================================================

def read_class_names(manifest_path):
    """CLASS_NAMES line from the training run manifest, in model order."""
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("CLASS_NAMES:"):
                names = ast.literal_eval(line.split(":", 1)[1].strip())
                assert len(names) == 23, f"expected 23 classes, got {len(names)}"
                return names
    raise ValueError(f"No CLASS_NAMES line in {manifest_path}")


def crop_of(label):
    return label.split("_", 1)[0]


def is_healthy(label):
    return label.endswith("_healthy")


# =====================================================================
# The custom augmentation layer, needed only to deserialize the training
# checkpoint. Copied verbatim from train_model.py (importing that file
# would start a training run).
# =====================================================================

def register_custom_objects():
    import tensorflow as tf
    from tensorflow.keras import layers

    class RandomDownsampleBlur(layers.Layer):
        def __init__(self, min_scale=0.6, max_scale=1.0, probability=0.35, **kwargs):
            super().__init__(**kwargs)
            self.min_scale = min_scale
            self.max_scale = max_scale
            self.probability = probability

        def call(self, images, training=None):
            return images  # inference only; never trained from here

        def get_config(self):
            config = super().get_config()
            config.update({
                "min_scale": self.min_scale,
                "max_scale": self.max_scale,
                "probability": self.probability,
            })
            return config

    return {"RandomDownsampleBlur": RandomDownsampleBlur}


# =====================================================================
# Reference preprocessing (numpy). Mirrors preprocess.dart exactly.
# Output: float32 HxWx3, raw 0-255 (the model normalises internally).
# =====================================================================

def _area_resample_1d(arr, out_len, axis):
    """Exact area-average resample along one axis (downscale only)."""
    in_len = arr.shape[axis]
    if out_len == in_len:
        return arr.astype(np.float64)
    arr = np.moveaxis(arr.astype(np.float64), axis, 0)
    scale = in_len / out_len
    out = np.zeros((out_len,) + arr.shape[1:], dtype=np.float64)
    for o in range(out_len):
        start = o * scale
        end = start + scale
        i = int(np.floor(start))
        acc = 0.0
        while i < end and i < in_len:
            lo = max(start, i)
            hi = min(end, i + 1)
            w = hi - lo
            if w > 0:
                acc = acc + arr[i] * w
            i += 1
        out[o] = acc / scale
    return np.moveaxis(out, 0, axis)


def area_downscale(rgb, max_dim=TRAIN_MAX_DIM):
    h, w = rgb.shape[:2]
    long_side = max(h, w)
    if long_side <= max_dim:
        return rgb.astype(np.float64)
    s = max_dim / long_side
    # floor(x + 0.5), not round(): Python rounds half to even, Dart doesn't.
    nh = max(1, int(np.floor(h * s + 0.5)))
    nw = max(1, int(np.floor(w * s + 0.5)))
    x = _area_resample_1d(rgb, nw, axis=1)
    x = _area_resample_1d(x, nh, axis=0)
    return x


def _bilinear_axis_coords(in_len, out_len):
    scale = in_len / out_len
    src = (np.arange(out_len) + 0.5) * scale - 0.5
    floor = np.floor(src)
    lerp = src - floor
    lo = np.clip(floor, 0, in_len - 1).astype(np.int64)
    hi = np.clip(np.ceil(src), 0, in_len - 1).astype(np.int64)
    return lo, hi, lerp


def bilinear_resize(img, out_h, out_w):
    """tf.image.resize(method='bilinear', antialias=False) semantics
    (half-pixel centres), which is what image_dataset_from_directory used."""
    in_h, in_w = img.shape[:2]
    y0, y1, fy = _bilinear_axis_coords(in_h, out_h)
    x0, x1, fx = _bilinear_axis_coords(in_w, out_w)
    img = img.astype(np.float64)
    top = img[y0][:, x0] * (1 - fx)[None, :, None] + img[y0][:, x1] * fx[None, :, None]
    bot = img[y1][:, x0] * (1 - fx)[None, :, None] + img[y1][:, x1] * fx[None, :, None]
    return top * (1 - fy)[:, None, None] + bot * fy[:, None, None]


def center_square_box(h, w, fraction):
    side = int(np.floor(min(h, w) * fraction + 0.5))
    top = (h - side) // 2
    left = (w - side) // 2
    return top, left, side


def reference_preprocess(rgb_uint8, square_fraction=None):
    """rgb_uint8: HxWx3 uint8 after EXIF orientation.
    square_fraction=None  -> gallery path: squash the whole image.
    square_fraction=0.8   -> camera path: centred square box of that size."""
    img = rgb_uint8
    if square_fraction is not None:
        top, left, side = center_square_box(img.shape[0], img.shape[1], square_fraction)
        img = img[top:top + side, left:left + side]
    img = area_downscale(img)
    out = bilinear_resize(img, IMG_SIZE, IMG_SIZE)
    return out.astype(np.float32)


def load_rgb(path):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(im, dtype=np.uint8)


# =====================================================================
# Decision policy (Python twin of decision_policy.dart), for calibration
# reports and field evaluation.
# =====================================================================

def apply_temperature(probs, temperature):
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    logits = np.log(p) / temperature
    logits -= logits.max()
    e = np.exp(logits)
    return e / e.sum()


def crop_mask(probs, labels, crop):
    idx = [i for i, l in enumerate(labels) if crop_of(l) == crop]
    sub = np.asarray(probs, dtype=np.float64)[idx]
    total = sub.sum()
    sub = sub / total if total > 0 else np.full(len(idx), 1.0 / len(idx))
    return [labels[i] for i in idx], sub


def decide(probs, labels, crop, cfg):
    p = apply_temperature(probs, cfg["temperature"])
    names, sub = crop_mask(p, labels, crop)
    order = np.argsort(-sub)
    ranked = [(names[i], float(sub[i])) for i in order]
    top_label, top_p = ranked[0]

    high = cfg["healthy_high"] if is_healthy(top_label) else cfg["high"]
    if top_p >= high:
        band = "high"
    elif top_p >= cfg["low"]:
        band = "medium"
    else:
        band = "low"

    result = {"top1": top_label, "top1_prob": top_p, "band": band,
              "top3": ranked[:3], "outcome": "diagnosis", "watch_for": None}
    if band == "low":
        result["outcome"] = "unsure"
        return result

    if is_healthy(top_label):
        diseases = [(l, q) for l, q in ranked if not is_healthy(l)]
        if diseases and diseases[0][1] >= cfg["watch_threshold"]:
            result["outcome"] = "mostly_healthy"
            result["watch_for"] = diseases[0][0]
        return result

    if len(ranked) > 1:
        pair = {ranked[0][0], ranked[1][0]}
        for a, b in CONFUSION_PAIRS:
            if pair == {a, b} and ranked[1][1] >= cfg["pair_min_second"]:
                result["outcome"] = "confusion_pair"
    return result


def load_policy(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def list_images(root):
    """(path, class_name) for root/<class>/*.jpg|png, sorted."""
    out = []
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                out.append((os.path.join(d, fn), cls))
    return out


def tflite_runner(model_path, threads=2):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=model_path, num_threads=threads)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]

    def run(batch_hwc_float):
        x = np.asarray(batch_hwc_float, dtype=np.float32)[None]
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        return interp.get_tensor(out["index"])[0].astype(np.float64)

    return run


# ---- same-source detection (build_dataset.py, check_leakage.py) ---------
# Augmented copies of one photo must never straddle train / val / test.

import re as _re

SOURCE_UUID = _re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", _re.I)
# Measured on hand-labelled pairs: true copies (mirrors, re-shoots seconds
# apart) were 0-1 bits apart, different leaves on the same background 3+.
NEAR_COPY_BITS = 2


def source_uuid(filename):
    """PlantVillage / Kaggle potato keep the source photo's UUID in every
    augmented copy (..._90deg, ..._newGGR) and across both datasets."""
    m = SOURCE_UUID.search(filename)
    return m.group(0).lower() if m else None


def fingerprint(path, max_dim=None):
    """64-bit dHash of the channel mean for each of the 8 flips / 90-degree
    turns (index 0 = as stored). Channel swaps leave the mean unchanged.

    max_dim: shrink exactly as build_dataset.copy_files does first, so a raw
    file and its dataset copy get (nearly) the same fingerprint."""
    from PIL import Image
    with Image.open(path) as im:
        if max_dim:
            im = im.convert("RGB")
            im.thumbnail((max_dim, max_dim), Image.LANCZOS)
        else:
            im.draft("RGB", (160, 160))  # fast JPEG decode at reduced size
        a = np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=2)
    small = np.asarray(Image.fromarray(a).resize((9, 9), Image.BILINEAR))
    out = []
    for k in range(4):
        for flip in (False, True):
            v = np.rot90(small, k)
            if flip:
                v = v[:, ::-1]
            bits = (v[:8, 1:] > v[:8, :-1]).flatten()
            out.append(int("".join("1" if b else "0" for b in bits), 2))
    return tuple(out)


def near_copies(fingerprints, queries=None, bits=NEAR_COPY_BITS):
    """For each query fingerprint, the indices of `fingerprints` within
    `bits` bits in any orientation (all pairs when queries is None).
    Comparing against all 8 orientations, not one canonical hash, is what
    keeps different leaves on the same white background apart."""
    ref = np.asarray(fingerprints, dtype=np.uint64)          # (N, 8)
    qs = ref if queries is None else np.asarray(queries, dtype=np.uint64)
    for q in qs:
        d = np.bitwise_count(ref ^ q[0]).min(axis=1)
        yield np.flatnonzero(d <= bits)


# Second opinion for near_copies() matches. The 8x8 hash cannot tell apart
# flat images (leaf close-ups, leaves on white paper): sampled 8x8 matches
# across classes were all different photos. 16x16 separated the labelled
# pairs: true copies <= 7.4% of bits apart, different leaves >= 14.5%
# (one outlier at 4.7%).
CONFIRM_FRACTION = 0.10


def fine_fingerprint(path):
    """256-bit dHash of the channel mean for each of the 8 orientations,
    as a (8, 256) bool array (index 0 = as stored)."""
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32).mean(axis=2)
    small = np.asarray(Image.fromarray(a).resize((17, 17), Image.BILINEAR))
    out = []
    for k in range(4):
        for flip in (False, True):
            v = np.rot90(small, k)
            if flip:
                v = v[:, ::-1]
            out.append((v[:16, 1:] > v[:16, :-1]).flatten())
    return np.array(out)


def is_copy(fine_a, fine_b, fraction=CONFIRM_FRACTION):
    """True when b, in some orientation, is within `fraction` of a."""
    return (fine_a[0] ^ fine_b).sum(axis=1).min() / fine_a.shape[1] <= fraction
