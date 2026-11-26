import os
import csv
import gc
import random
import shutil
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")   # Non-interactive backend — no GUI overhead, saves RAM
import matplotlib.pyplot as plt

from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image_dataset_from_directory
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    ReduceLROnPlateau,
    CSVLogger,
)
try:
    from tensorflow.keras.callbacks import BackupAndRestore
except ImportError:
    from tensorflow.keras.callbacks.experimental import BackupAndRestore

from sklearn.metrics import classification_report, confusion_matrix, recall_score, precision_score
import seaborn as sns

# =====================================================================
# COLAB SETUP -- mount Drive and extract the uploaded dataset zip
#
# Not needed on the local machine (this section is skipped there via the
# ImportError guard). On Colab: mounts Drive to reach the zip you
# uploaded, then extracts it onto Colab's own local disk (/content/) --
# not read directly off the Drive mount, since Drive's FUSE mount handles
# many small file reads (thousands of individual JPEGs) far slower than
# local disk. Only the single zip file crosses the Drive mount; every
# training-time file read after that is local.
# =====================================================================

# Robust Colab detection - works whether you %run or !python the file
IN_COLAB = False
drive = None
try:
    from google.colab import drive as _colab_drive
    # Check we are actually inside Colab kernel (get_ipython().kernel exists)
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is not None and getattr(ip, 'kernel', None) is not None:
            IN_COLAB = True
            drive = _colab_drive
    except Exception:
        # If IPython check fails, fallback to /content existence check
        import os as _os
        if _os.path.exists("/content"):
            IN_COLAB = True
            drive = _colab_drive
except ImportError:
    IN_COLAB = False

if IN_COLAB:
    try:
        drive.mount("/content/drive")
    except Exception as e:
        # This happens if you ran !python train_model_colab.py instead of running cells
        # In that case, mount manually in a separate cell first:
        #   from google.colab import drive; drive.mount('/content/drive')
        # Then re-run this script with %run or import
        print(f"[WARNING] drive.mount() failed: {e}")
        print("[INFO] If you used !python, run mount in a notebook cell first, then use %run train_model_colab.py")
        # Don't crash - assume drive already mounted
        if os.path.exists("/content/drive/MyDrive"):
            print("[INFO] /content/drive/MyDrive found, continuing anyway...")
        else:
            print("[ERROR] Drive not mounted. Please mount it first in a cell.")
            IN_COLAB = False

    # Where zipping/zip_and_upload_to_drive.py puts the zip.
    DRIVE_ZIP_PATH = "/content/drive/MyDrive/CropShield/dataset_classification_grouped.zip"
    LOCAL_EXTRACT_ROOT = "/content/CropShield Data"

    import zipfile

    if not os.path.exists(LOCAL_EXTRACT_ROOT):
        print(f"Extracting {DRIVE_ZIP_PATH} -> {LOCAL_EXTRACT_ROOT} ...")
        os.makedirs(LOCAL_EXTRACT_ROOT, exist_ok=True)
        with zipfile.ZipFile(DRIVE_ZIP_PATH, "r") as zf:
            zf.extractall(LOCAL_EXTRACT_ROOT)
        print("Extraction complete.")
    else:
        print(f"{LOCAL_EXTRACT_ROOT} already exists locally -- skipping re-extraction "
              "(delete it first if you uploaded a newer zip and want a fresh extract).")

# =====================================================================
# CANONICAL BASELINE — full augmentation, on the reproducibility-fixed
# dataset
#
# HOW WE GOT HERE
# ----------------
# Stage 1 (confounded run): merge + full augmentation overhaul in one
#   run. 92.48% weighted accuracy -- the best of everything tested --
#   but bean_rust recall regressed (69.40% pre-merge -> 64.89%) and
#   bean_healthy precision collapsed to 71.34%. Two changes bundled
#   together, cause unclear.
# Stage 2 (full reversion): augmentation fully reverted to flip+5deg
#   rotation only. 88.05% accuracy -- worse than the confounded run AND
#   worse than the pre-merge baseline. bean_rust fell further to
#   60.64%. Phase 2's CSV log showed why: val_loss barely moved across
#   27 epochs (3.5% relative improvement) -- with almost no augmentation
#   variability, the unfrozen backbone converged immediately and
#   ReduceLROnPlateau's decay locked it in place before real fine-tuning
#   could happen.
# Stage 3 (drop brightness only): kept rotation+contrast at full
#   strength, dropped only brightness. 87.70% accuracy -- slightly worse
#   than full reversion, not better. bean_rust recall 63.83%, still in
#   the same depressed band as stages 1 and 2. This ruled out "rotation
#   + contrast alone are sufficient" as an explanation.
#
# Across all three post-merge configurations, bean_rust recall stayed
# inside a 60.6%-64.9% band, never approaching the 69.4% pre-merge
# figure, regardless of which augmentation lever was pulled. That
# pattern -- plus the same persistent gap showing up on classes with no
# relationship to the merge at all (tomato_early_blight,
# tomato_leaf_mold, maize_streak_virus) -- pointed at the comparison
# itself being invalid rather than augmentation being under-tuned:
# build_dataset.py shuffled files with no seed set on Python's random
# module (RANDOM_SEED only ever reached train_test_split's random_state,
# which fixes split proportions given an ordering, not the ordering
# itself). Rebuilding the dataset for the maize merge likely reshuffled
# every class, not just maize, making the pre-merge baseline an
# apples-to-oranges comparison for anything trained on the rebuilt data.
# That bug is now fixed in build_dataset.py (deterministic per-class
# seeding via hashlib, plus a wipe-before-rebuild safety check).
#
# THIS RUN
# ---------
# Full augmentation restored (RandomRotation 0.10, RandomContrast 0.15,
# RandomBrightness 0.10) -- the best-performing config found across all
# three stages -- trained on the newly-rebuilt, now-reproducible
# dataset. This is not another ablation step: augmentation is not the
# variable under test here. The goal is a single trustworthy baseline
# number on data that will not silently shift under future rebuilds.
# bean_rust and bean_healthy still need a real fix -- most likely
# sourcing/auditing more early-stage rust images, per the original
# pre-augmentation-chain diagnosis -- but that's a separate next step
# once this baseline is in hand.
#
# ENGINEERING CARRIED FORWARD FROM THE ABLATION SCRIPTS
# --------------------------------------------------------
# - BackupAndRestore on both phases: re-run this exact script after any
#   interruption, no flag needed.
# - Skip-logic: if a phase's final checkpoint already exists, it's
#   loaded directly rather than retrained.
# - ModelCheckpoint monitors val_loss (not val_accuracy) on both phases,
#   matching EarlyStopping, so a reloaded checkpoint always matches what
#   restore_best_weights would have picked in an uninterrupted run.
# - Defensive assertions on class count/names before any training starts.
#
# CRITICAL BUG FIX -- invalidates every Phase 2 result since Stage 2
# ----------------------------------------------------------------------
# The backbone lookup (`for layer in model.layers: if isinstance(layer,
# tf.keras.Model): ...`) matched the `augmentation` Sequential -- which is
# also a Model subclass and appears earlier in model.layers than the real
# backbone -- and broke immediately without ever finding MobileNetV2.
# Consequence: base_model.trainable=True was applied to augmentation
# (0 trainable params, no-op) and the freeze loop's [:-20] slice on
# augmentation's 4 layers was empty, so it did nothing either. The real
# backbone stayed trainable=False (as set in Phase 1) for the entire
# duration of every "Phase 2" run that used this lookup -- full reversion,
# drop-brightness, and both canonical-run attempts. None of those runs
# ever fine-tuned anything; they continued training only the final Dense
# layer at a lower learning rate. The confounded run is unaffected (it
# predates this lookup and referenced base_model directly) and remains
# the only trustworthy Phase 2 result from the whole ablation chain.
#
# First attempted fix excluded `augmentation` by object identity
# (`layer is not augmentation`) -- this failed too, and for an instructive
# reason: it only works when the model is built fresh in the same process.
# When Phase 1 is skipped and the model is loaded from disk instead,
# tf.keras.models.load_model() deserializes brand-new layer objects, so
# the augmentation block inside the loaded model is a different Python
# object than the script's standalone `augmentation` variable. Identity
# comparison can't tell them apart post-deserialization. The defensive
# assertion below caught this on the very next run, before it could waste
# another training cycle.
#
# Fixed for real by selecting structurally instead: among all nested
# Model-type sub-layers, pick the one with the most nested layers.
# augmentation has 5 static preprocessing layers (4 original +
# RandomDownsampleBlur added for the bean-merge sharpness fix); the real
# backbone has 100+ regardless of whether the model was just built or
# just loaded from disk -- so this is robust to both code paths.
# =====================================================================

# =====================================================
# CPU THREAD TUNING -- local machine only; irrelevant on Colab's GPU
# runtime (thread-count tuning affects CPU op scheduling and doesn't
# help or hurt when the backbone runs on GPU), so skipped there.
# =====================================================

if not IN_COLAB:
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(2)

# =====================================================
# MIXED PRECISION -- GPU/TPU-only benefit (tensor cores). On the local
# CPU-only machine this adds float16<->float32 casting overhead with no
# corresponding speedup, so it's now gated to Colab only. Previously
# unconditional in this script -- if you've been running this on the
# local machine, this is a behavior change (the local run now trains in
# plain float32 rather than mixed_float16 as before).
# =====================================================

if IN_COLAB:
    tf.keras.mixed_precision.set_global_policy("mixed_float16")

# =====================================================
# REPRODUCIBILITY
# =====================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# =====================================================
# PATHS
# =====================================================

if IN_COLAB:
    DATASET_PATH = os.path.join(LOCAL_EXTRACT_ROOT, "dataset_classification_grouped")
else:
    DATASET_PATH = r"C:\Users\Certified_loner\Desktop\projects\CropShield\CropShield Data\dataset_classification_grouped"

TRAIN_DIR = os.path.join(DATASET_PATH, "train")
VAL_DIR   = os.path.join(DATASET_PATH, "val")
TEST_DIR  = os.path.join(DATASET_PATH, "test")

# New run name -- this run bundles TWO changes at once: the merged
# Mendeley bean data AND a bump from 96px to 128px. That means a result
# here can't be cleanly attributed to either change alone -- if you want
# to know which one actually helped bean_rust/bean_angular_leaf_spot,
# that requires the separate 96px+merge-only run (a different RUN_NAME,
# not overwritten by this one) as a comparison point.
# 2026-11: first run on the source-grouped split (build_dataset.py fix 3).
# Same model and settings as 23class_128px_fullaug_beanmerge_v1, so a change
# in test accuracy comes from removing the leak, not from the model.
RUN_NAME = "23class_128px_fullaug_grouped_v1"

MODEL_DIR  = os.path.join("models",  RUN_NAME)
OUTPUT_DIR = os.path.join("outputs", RUN_NAME)

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

BACKUP_DIR_PHASE1 = os.path.join(MODEL_DIR, "backup_phase1")
BACKUP_DIR_PHASE2 = os.path.join(MODEL_DIR, "backup_phase2")

# =====================================================
# RESUME CONTROL
#
# BackupAndRestore and CSVLogger(append=True) were previously
# unconditional: every invocation targeting this RUN_NAME would either
# silently resume from whatever was sitting in backup_dir (even a stale
# checkpoint from an earlier, buggy version of this script) or silently
# append onto whatever was already in the CSV log. That's what produced
# log_phase2.csv's duplicate/interleaved epoch blocks -- multiple
# separate invocations during the backbone-freeze debugging process all
# wrote into the same files because RUN_NAME never changed between them.
#
# These two flags make fresh-vs-resume an explicit per-phase decision
# instead of something inferred from whatever happens to be on disk.
# Independent per phase on purpose: resuming an interrupted Phase 1
# must not force Phase 2 (which hasn't started yet) into "resume" mode
# too, or it'll raise on startup with nothing to resume from.
#
# Leave both False for any new run, or any rerun after a code/config
# change. Only flip the relevant one to True when deliberately
# continuing a run that was cut off mid-phase (e.g. a power outage)
# with the SAME code and SAME RUN_NAME.
# =====================================================

RESUME_PHASE1 = False
RESUME_PHASE2 = False


def prepare_phase_run_state(backup_dir, csv_log_path, resume, phase_label):
    """
    Explicit fresh-vs-resume gate for a phase's BackupAndRestore backup
    dir and CSVLogger output. Call this ONLY inside the branch where a
    phase is actually about to train (i.e. the skip-check's `else`) --
    never on the skip branch, since a completed phase's saved artifacts
    should never be touched.

    resume=False: wipes any stale backup_dir + csv_log_path before
    training starts, so BackupAndRestore can't silently resume from an
    old checkpoint and CSVLogger can't silently append onto an old log.

    resume=True: requires a valid checkpoint to already exist in
    backup_dir. Raises loudly instead of silently starting fresh if one
    doesn't -- a wrong resume flag should fail immediately, not produce
    a confusing training run.
    """
    if resume:
        if not os.path.exists(backup_dir) or not os.listdir(backup_dir):
            raise RuntimeError(
                f"[{phase_label}] resume=True but no checkpoint exists at "
                f"{backup_dir}. There's nothing to resume from -- set "
                f"RESUME_{phase_label.upper().replace(' ', '')} back to "
                f"False to start this phase fresh."
            )
        print(f"[{phase_label}] RESUME: continuing from {backup_dir}")
    else:
        if os.path.exists(backup_dir):
            print(f"[{phase_label}] FRESH START: wiping stale backup state at {backup_dir}")
            shutil.rmtree(backup_dir)
        if os.path.exists(csv_log_path):
            print(f"[{phase_label}] FRESH START: wiping stale training log at {csv_log_path}")
            os.remove(csv_log_path)

    os.makedirs(backup_dir, exist_ok=True)


# =====================================================
# CONFIG
# =====================================================

IMG_SIZE         = (128, 128)
BATCH_SIZE       = 16
EPOCHS_PHASE1    = 20
EPOCHS_PHASE2    = 35

# =====================================================
# LOAD DATASETS
# =====================================================

print("\nLoading datasets...\n")

train_ds = image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED, label_mode="int",
)
val_ds = image_dataset_from_directory(
    VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, seed=SEED, label_mode="int",
)
test_ds = image_dataset_from_directory(
    TEST_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE, shuffle=False, label_mode="int",
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("\nClasses found:")
for c in class_names:
    print(f"  - {c}")
print(f"\nTotal classes: {num_classes}")

# =====================================================
# DEFENSIVE CHECKS
# =====================================================

EXPECTED_NUM_CLASSES = 23

assert num_classes == EXPECTED_NUM_CLASSES, (
    f"Expected {EXPECTED_NUM_CLASSES} classes (merged maize dataset), "
    f"found {num_classes}. Check DATASET_PATH points at the rebuilt "
    f"23-class dataset, not a stale 24-class version."
)
assert "maize_leaf_blight_or_spot" in class_names, (
    "Merged maize class 'maize_leaf_blight_or_spot' not found."
)
assert "maize_leaf_blight" not in class_names and "maize_leaf_spot" not in class_names, (
    "Old unmerged maize classes are still present — dataset is stale."
)

print("\n[OK] Dataset class checks passed (23 classes, merge confirmed present).")

# =====================================================
# RUN MANIFEST
# =====================================================

manifest_path = os.path.join(OUTPUT_DIR, "run_manifest.txt")
with open(manifest_path, "w") as f:
    f.write(f"RUN_NAME: {RUN_NAME}\n")
    f.write("PURPOSE: Canonical baseline -- full augmentation config, trained on the\n")
    f.write("         reproducibility-fixed dataset (see build_dataset.py fix). Not an\n")
    f.write("         ablation step; augmentation is not the variable under test here.\n")
    f.write("RESUME_CAPABLE: True (BackupAndRestore, both phases)\n")
    f.write("DATASET NOTE: This dataset was rebuilt with deterministic per-class\n")
    f.write("              seeding (hashlib-based) -- NOT directly comparable to any\n")
    f.write("              of the four prior runs (pre_merge_96px, confounded,\n")
    f.write("              full_reversion, drop_brightness), all of which trained on\n")
    f.write("              non-reproducibly-shuffled data. Treat this run's numbers as\n")
    f.write("              the new reference point going forward.\n")
    f.write(f"DATASET_PATH: {DATASET_PATH}\n")
    f.write(f"NUM_CLASSES: {num_classes}\n")
    f.write(f"IMG_SIZE: {IMG_SIZE}\n")
    f.write(f"BATCH_SIZE: {BATCH_SIZE}\n")
    f.write(f"EPOCHS_PHASE1: {EPOCHS_PHASE1}\n")
    f.write(f"EPOCHS_PHASE2: {EPOCHS_PHASE2}\n")
    f.write("AUGMENTATION: RandomFlip(horizontal) + RandomRotation(0.10) + "
            "RandomContrast(0.15) + RandomBrightness(0.10) -- full overhaul, "
            "the best-performing config across all three ablation stages\n")
    f.write("AUGMENTATION (added this run): RandomDownsampleBlur(min_scale=0.6, "
            "max_scale=1.0, probability=0.35) -- counters the class-correlated "
            "sharpness confound introduced by merging the Mendeley bean data "
            "(see learnings-and-bugs.md); not part of the original ablation history\n")
    f.write("CHECKPOINT MONITOR: val_loss (both phases) -- aligned with EarlyStopping\n")
    f.write(f"SEED: {SEED}\n")
    f.write(f"CLASS_NAMES: {class_names}\n")

print(f"Run manifest saved to: {manifest_path}")

# =====================================================
# CLASS DISTRIBUTION
# =====================================================

print("\nTraining class distribution:")
for cls in class_names:
    count = len(list(Path(TRAIN_DIR, cls).glob("*")))
    print(f"  {cls}: {count}")

# =====================================================
# DATA PIPELINE
# =====================================================

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds   = val_ds.prefetch(AUTOTUNE)
test_ds  = test_ds.prefetch(AUTOTUNE)

# =====================================================
# RANDOM DOWNSAMPLE-BLUR
#
# Added specifically because the bean classes now mix two sources with
# opposite, class-correlated sharpness signatures: CropShield's original
# data (healthy sharper than diseased, d=0.60) and the merged Mendeley
# data (healthy blurrier than diseased, d=0.82-1.32 -- see
# learnings-and-bugs.md). Neither direction is a real disease feature --
# both are acquisition artifacts. Randomizing sharpness within every
# class, for every source, stops the network from using either as a
# shortcut. Implemented as downsample-then-upsample (bilinear) rather
# than a hand-rolled Gaussian kernel -- simpler, no custom conv shape
# handling, and TF-native (no tensorflow_addons dependency, which is
# no longer maintained).
#
# No-op at inference (training=False), so this only affects what the
# model sees during training, never evaluation or deployment.
# =====================================================

class RandomDownsampleBlur(layers.Layer):
    def __init__(self, min_scale=0.6, max_scale=1.0, probability=0.35, **kwargs):
        super().__init__(**kwargs)
        self.min_scale = min_scale
        self.max_scale = max_scale
        self.probability = probability

    def call(self, images, training=None):
        if not training:
            return images

        orig_dtype = images.dtype
        images_f32 = tf.cast(images, tf.float32)
        height = tf.shape(images_f32)[1]
        width = tf.shape(images_f32)[2]

        def blur_one(img):
            def do_blur():
                scale = tf.random.uniform([], self.min_scale, self.max_scale)
                small_h = tf.maximum(tf.cast(tf.cast(height, tf.float32) * scale, tf.int32), 1)
                small_w = tf.maximum(tf.cast(tf.cast(width, tf.float32) * scale, tf.int32), 1)
                small = tf.image.resize(img[tf.newaxis], [small_h, small_w], method="bilinear")
                back = tf.image.resize(small, [height, width], method="bilinear")
                return back[0]

            apply = tf.random.uniform([], 0.0, 1.0) < self.probability
            return tf.cond(apply, do_blur, lambda: img)

        blurred = tf.map_fn(blur_one, images_f32, fn_output_signature=tf.float32)
        return tf.cast(blurred, orig_dtype)

    def get_config(self):
        config = super().get_config()
        config.update({
            "min_scale": self.min_scale,
            "max_scale": self.max_scale,
            "probability": self.probability,
        })
        return config


# =====================================================
# DATA AUGMENTATION — full overhaul restored, plus RandomDownsampleBlur
# (RandomRotation 0.10, RandomContrast 0.15, RandomBrightness 0.10 are
# the config that performed best across all three ablation stages and
# are unchanged here; RandomDownsampleBlur is new, added for the
# bean-merge sharpness-confound reason above, not part of that ablation
# history)
# =====================================================

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.10),
    layers.RandomContrast(0.15),
    layers.RandomBrightness(0.10),
    RandomDownsampleBlur(min_scale=0.6, max_scale=1.0, probability=0.35),
], name="augmentation")

# =====================================================
# PHASE 1 — Train head only (resumable / skippable)
# =====================================================

best_phase1_path = os.path.join(MODEL_DIR, "best_phase1.keras")
history1 = None

if os.path.exists(best_phase1_path):
    print(
        f"\n[Phase 1] Found existing checkpoint at {best_phase1_path} — "
        f"Phase 1 already completed in a previous invocation. Skipping "
        f"Phase 1 training and loading this checkpoint directly.\n"
    )
    model = tf.keras.models.load_model(best_phase1_path)

else:
    print("\nLoading MobileNetV2 (alpha=0.75, 96×96)...\n")

    base_model = MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet",
        alpha=0.75,
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)

    model = Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    print("\nModel summary:\n")
    model.summary()

    log_phase1_path = os.path.join(OUTPUT_DIR, "log_phase1.csv")
    prepare_phase_run_state(
        BACKUP_DIR_PHASE1, log_phase1_path, resume=RESUME_PHASE1, phase_label="Phase 1"
    )

    callbacks_phase1 = [
        BackupAndRestore(backup_dir=BACKUP_DIR_PHASE1),
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1),
        ModelCheckpoint(filepath=best_phase1_path, monitor="val_loss", save_best_only=True, verbose=1),
        CSVLogger(log_phase1_path, append=RESUME_PHASE1),
    ]

    print("\n[Phase 1] Training classification head (backbone frozen)...\n")

    history1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_PHASE1,
        callbacks=callbacks_phase1,
    )

# =====================================================
# Locate the backbone sub-model for Phase 2 fine-tuning.
# =====================================================

base_model = None
model_sublayers = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]

if not model_sublayers:
    raise RuntimeError(
        "No nested Model-type sub-layer found in the loaded model. "
        "Inspect model.summary() and adjust the layer lookup."
    )

# Pick by structure (most nested layers), not identity or name.
# An earlier version of this check excluded `augmentation` by comparing
# object identity (`layer is not augmentation`). That works only when the
# model is built fresh in the same process. When Phase 1 is skipped and
# the model is loaded from disk instead, tf.keras.models.load_model()
# deserializes brand-new layer objects -- the augmentation block inside
# the loaded model is a different Python object than the script's
# standalone `augmentation` variable, even though they're functionally
# identical. `is not augmentation` is True for BOTH the deserialized
# augmentation AND the real backbone in that case, so identity can't
# distinguish them post-deserialization. augmentation has 5 static
# preprocessing layers (4 original + RandomDownsampleBlur added for the
# bean-merge sharpness fix); the real backbone has 100+ regardless of
# whether the model was just built or just loaded -- so selecting by
# layer count is robust to both paths.
base_model = max(model_sublayers, key=lambda l: len(l.layers))

# Defensive check: the real backbone has 100+ nested layers (154 at
# alpha=0.75/96px); the augmentation block has 4. This assertion exists
# specifically so that if the lookup above ever again finds the wrong
# sub-model, Phase 2 fails loudly instead of silently training nothing
# for 20+ epochs. It did exactly this and caught the identity-based
# version of this bug before it could waste another run.
assert len(base_model.layers) > 20, (
    f"Located sub-model '{base_model.name}' has only {len(base_model.layers)} "
    f"layers -- too few to be the MobileNetV2 backbone. The lookup above "
    f"likely found the wrong sub-model (e.g. augmentation). Aborting rather "
    f"than silently fine-tuning nothing."
)

# =====================================================
# PHASE 2 — Fine-tune top 20 backbone layers (resumable / skippable)
# =====================================================

best_phase2_path  = os.path.join(MODEL_DIR, "best_phase2.keras")
final_model_path  = os.path.join(MODEL_DIR, "cropshield_model_final.keras")
history2 = None

if os.path.exists(final_model_path):
    print(
        f"\n[Phase 2] Found existing final model at {final_model_path} — "
        f"training already completed in a previous invocation. Loading "
        f"it directly and skipping straight to evaluation.\n"
    )
    model = tf.keras.models.load_model(final_model_path)

else:
    print("\n[Phase 2] Fine-tuning top 20 backbone layers...\n")

    base_model.trainable = True
    for layer in base_model.layers[:-20]:
        layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    log_phase2_path = os.path.join(OUTPUT_DIR, "log_phase2.csv")
    prepare_phase_run_state(
        BACKUP_DIR_PHASE2, log_phase2_path, resume=RESUME_PHASE2, phase_label="Phase 2"
    )

    callbacks_phase2 = [
        BackupAndRestore(backup_dir=BACKUP_DIR_PHASE2),
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3, min_lr=1e-7, verbose=1),
        ModelCheckpoint(filepath=best_phase2_path, monitor="val_loss", save_best_only=True, verbose=1),
        CSVLogger(log_phase2_path, append=RESUME_PHASE2),
    ]

    history2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS_PHASE2,
        callbacks=callbacks_phase2,
    )

# =====================================================
# TEST EVALUATION — aggregate
# =====================================================

print("\nEvaluating on test set...\n")

test_loss, test_acc = model.evaluate(test_ds, verbose=1)

print(f"\nFinal test accuracy : {test_acc:.4f}")
print(f"Final test loss     : {test_loss:.4f}")

model.save(final_model_path)
print(f"\nModel saved to: {final_model_path}")

# =====================================================
# PER-CLASS EVALUATION
# =====================================================

print("\nRunning per-class evaluation...\n")

gc.collect()

y_true = []
y_pred = []

for images, labels in test_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(labels.numpy())
    y_pred.extend(np.argmax(preds, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
print(report)

report_path = os.path.join(OUTPUT_DIR, "classification_report.txt")
with open(report_path, "w") as f:
    f.write(report)
print(f"Classification report saved to: {report_path}")

cm = confusion_matrix(y_true, y_pred, normalize="true")
fig, ax = plt.subplots(figsize=(18, 16))
sns.heatmap(
    cm, annot=True, fmt=".2f", cmap="Blues",
    xticklabels=class_names, yticklabels=class_names, ax=ax,
    linewidths=0.4, linecolor="white", annot_kws={"size": 7},
)
ax.set_title("Normalised confusion matrix (row = true class)", fontsize=13, pad=14)
ax.set_xlabel("Predicted label", fontsize=11)
ax.set_ylabel("True label", fontsize=11)
plt.xticks(rotation=45, ha="right", fontsize=8)
plt.yticks(rotation=0, fontsize=8)
plt.tight_layout()

cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
plt.savefig(cm_path, dpi=150)
plt.close()
print(f"Confusion matrix saved to: {cm_path}")

per_class_recall = recall_score(y_true, y_pred, average=None)
ranked = sorted(zip(class_names, per_class_recall), key=lambda x: x[1])

print("\nPer-class recall — worst to best:")
print("-" * 45)
for name, recall in ranked:
    flag = ""
    if recall < 0.70:
        flag = "  <<< CRITICAL"
    elif recall < 0.85:
        flag = "  <<  WARNING"
    print(f"  {name:<35} {recall:.4f}{flag}")

# =====================================================
# CONTEXT COMPARISON (informative only)
#
# NOT a controlled ablation check -- this run trained on a rebuilt,
# reproducible dataset that differs from the one all four prior runs
# used. These numbers are shown for orientation, not as a pass/fail
# test against any single variable.
# =====================================================

PRE_MERGE_96PX_RECALL = {
    "bean_rust": 0.694, "bean_angular_leaf_spot": 0.771, "bean_healthy": 0.985,
    "maize_streak_virus": 0.875, "tomato_leaf_mold": 0.902,
    "tomato_spider_mites": 0.972, "tomato_early_blight": 0.813,
    "tomato_target_spot": 0.957,
}
CONFOUNDED_RUN_RECALL = {
    "bean_rust": 0.6489, "bean_angular_leaf_spot": 0.7739, "bean_healthy": 0.9942,
    "maize_leaf_blight_or_spot": 0.8468, "maize_streak_virus": 0.8580,
    "tomato_leaf_mold": 0.8322, "tomato_spider_mites": 0.9127,
    "tomato_early_blight": 0.7933, "tomato_target_spot": 0.9668,
}
FULL_REVERSION_RUN_RECALL = {
    "bean_rust": 0.6064, "bean_angular_leaf_spot": 0.6968, "bean_healthy": 0.9534,
    "maize_leaf_blight_or_spot": 0.8215, "maize_streak_virus": 0.7754,
    "tomato_leaf_mold": 0.6783, "tomato_spider_mites": 0.8294,
    "tomato_early_blight": 0.5800, "tomato_target_spot": 0.9147,
}
DROP_BRIGHTNESS_RUN_RECALL = {
    "bean_rust": 0.6383, "bean_angular_leaf_spot": 0.7314, "bean_healthy": 0.9359,
    "maize_leaf_blight_or_spot": 0.7886, "maize_streak_virus": 0.7678,
    "tomato_leaf_mold": 0.7063, "tomato_spider_mites": 0.8611,
    "tomato_early_blight": 0.5667, "tomato_target_spot": 0.8910,
}

WEIGHTED_ACCURACY_HISTORY = {
    "pre_merge_96px": 0.9160,
    "confounded": 0.9248,
    "full_reversion": 0.8805,
    "drop_brightness": 0.8770,
}

per_class_precision = precision_score(y_true, y_pred, average=None)
class_index = {name: i for i, name in enumerate(class_names)}

print("\n" + "=" * 96)
print("CONTEXT COMPARISON (informative only)")
print("=" * 96)
print(
    "NOTE: confounded and pre_merge_96px are genuine backbone fine-tuning\n"
    "runs. full_revert and drop_brt were affected by a backbone-freeze bug\n"
    "(fixed in this script) that left the backbone untrained in those runs --\n"
    "treat those two columns as uninformative, not as evidence about\n"
    "augmentation. ALL four historical columns were also trained at 96px on\n"
    "pre-bean-merge data; THIS run is 128px with the Mendeley bean data\n"
    "merged in -- two changes at once relative to every column shown below,\n"
    "so a difference here can't be attributed to resolution, data, or either\n"
    "one alone without the separate 96px+merge-only run as a comparison point.\n"
)
print(f"{'class (recall)':<26}{'this_run':>9}{'pre_merge':>10}{'confounded':>11}{'full_rev':>10}{'drop_brt':>10}")
print("-" * 96)

watchlist = sorted(
    set(PRE_MERGE_96PX_RECALL) | set(CONFOUNDED_RUN_RECALL)
    | set(FULL_REVERSION_RUN_RECALL) | set(DROP_BRIGHTNESS_RUN_RECALL)
)
for cls in watchlist:
    if cls not in class_index:
        continue
    this_run = per_class_recall[class_index[cls]]
    vals = [
        PRE_MERGE_96PX_RECALL.get(cls), CONFOUNDED_RUN_RECALL.get(cls),
        FULL_REVERSION_RUN_RECALL.get(cls), DROP_BRIGHTNESS_RUN_RECALL.get(cls),
    ]
    val_strs = [f"{v:.4f}" if v is not None else "n/a" for v in vals]
    print(f"{cls:<26}{this_run:>9.4f}{val_strs[0]:>10}{val_strs[1]:>11}{val_strs[2]:>10}{val_strs[3]:>10}")

print("-" * 96)
print(
    f"{'WEIGHTED TEST ACCURACY':<26}{test_acc:>9.4f}"
    f"{WEIGHTED_ACCURACY_HISTORY['pre_merge_96px']:>10.4f}"
    f"{WEIGHTED_ACCURACY_HISTORY['confounded']:>11.4f}"
    f"{WEIGHTED_ACCURACY_HISTORY['full_reversion']:>10.4f}"
    f"{WEIGHTED_ACCURACY_HISTORY['drop_brightness']:>10.4f}"
)
print("=" * 96)
print(
    "\nThis run establishes the new baseline going forward. If bean_rust\n"
    "recall and bean_healthy precision are still weak here, that's real\n"
    "information -- it means the problem survives a clean, reproducible\n"
    "dataset and genuinely needs a data-level fix (more/better early-stage\n"
    "rust images), not further augmentation tuning.\n"
)

# =====================================================
# COMBINED TRAINING CURVES
# =====================================================

def get_phase_history(history_obj, csv_path,
                       keys=("accuracy", "val_accuracy", "loss", "val_loss")):
    if history_obj is not None:
        return {k: history_obj.history[k] for k in keys}
    if os.path.exists(csv_path):
        result = {k: [] for k in keys}
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for k in keys:
                    result[k].append(float(row[k]))
        return result
    return None

gc.collect()

phase1_hist = get_phase_history(history1, os.path.join(OUTPUT_DIR, "log_phase1.csv"))
phase2_hist = get_phase_history(history2, os.path.join(OUTPUT_DIR, "log_phase2.csv"))

acc = val_acc = loss = val_loss = None
phase_boundary = 0

if phase1_hist is not None and phase2_hist is not None:
    acc      = phase1_hist["accuracy"]      + phase2_hist["accuracy"]
    val_acc  = phase1_hist["val_accuracy"]  + phase2_hist["val_accuracy"]
    loss     = phase1_hist["loss"]          + phase2_hist["loss"]
    val_loss = phase1_hist["val_loss"]      + phase2_hist["val_loss"]
    phase_boundary = len(phase1_hist["accuracy"])
elif phase2_hist is not None:
    acc, val_acc, loss, val_loss = (
        phase2_hist["accuracy"], phase2_hist["val_accuracy"],
        phase2_hist["loss"], phase2_hist["val_loss"],
    )
    print("[WARNING] Phase 1 history unavailable — plot shows Phase 2 only.")
elif phase1_hist is not None:
    acc, val_acc, loss, val_loss = (
        phase1_hist["accuracy"], phase1_hist["val_accuracy"],
        phase1_hist["loss"], phase1_hist["val_loss"],
    )
    print("[WARNING] Phase 2 history unavailable — plot shows Phase 1 only.")
else:
    print("[WARNING] No training history available from either phase — skipping training-curve plot.")

if acc is not None:
    ep = range(len(acc))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, train_vals, val_vals, title in [
        (axes[0], acc,  val_acc,  "Accuracy"),
        (axes[1], loss, val_loss, "Loss"),
    ]:
        ax.plot(ep, train_vals, label="Train")
        ax.plot(ep, val_vals,   label="Validation")
        if phase_boundary > 0:
            ax.axvline(x=phase_boundary - 0.5, color="grey", linestyle="--",
                       linewidth=1, label="Fine-tune start")
        ax.set_title(f"Training vs Validation {title}")
        ax.set_xlabel("Epoch")
        ax.legend()
    plt.tight_layout()

    plot_path = os.path.join(OUTPUT_DIR, "training_results.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"\nTraining graph saved to: {plot_path}")

print(f"\nAll outputs for this run are under: {OUTPUT_DIR}")
print(f"Model checkpoints for this run are under: {MODEL_DIR}")
print("\nDone.")
