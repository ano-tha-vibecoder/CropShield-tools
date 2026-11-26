import os
import shutil
import random
import hashlib
from pathlib import Path
from PIL import Image

# ======================================================================
# FIXES APPLIED IN THIS VERSION
#
# 1. NON-REPRODUCIBLE SHUFFLE (the bug that likely explains why bean_rust
#    and other unrelated classes never recovered across three augmentation
#    ablation runs): random.shuffle(image_files) was called with no
#    preceding random.seed(). RANDOM_SEED was only ever passed to
#    train_test_split's random_state, which fixes the SPLIT PROPORTIONS
#    given a particular input order -- it does nothing to fix the input
#    order itself. Every run produced a different shuffle, so re-running
#    this script (as was done to build the merged 23-class dataset)
#    likely put different bean/tomato/potato images into train/val/test
#    than the original pre-merge build did, even though maize was the
#    only class that was supposed to change.
#
#    Fixed by: sorting each class's file list before shuffling (removes
#    dependence on os.listdir()'s unordered, filesystem-dependent
#    enumeration), then seeding random with a per-class-name-derived seed
#    (via hashlib, NOT Python's built-in hash() -- hash() on strings is
#    randomized per-process by default since Python 3.3 and is NOT stable
#    across runs, which would silently reintroduce this exact bug).
#    Per-class seeding also means each class's split is independent of
#    which other classes exist or what order they're processed in -- so
#    adding, removing, or merging a class in the future no longer changes
#    the split for every OTHER class, unlike a single global seed would.
#
# 2. NO WIPE BEFORE REBUILD: the version of this script on file creates
#    output folders with exist_ok=True but never clears prior contents.
#    Re-running it without a wipe step risks exactly the class-doubling
#    bug already flagged as a known risk -- orphaned old copies sitting
#    alongside new ones. Added an explicit wipe with a path-name safety
#    check before deleting anything, since OUTPUT_PATH is an absolute
#    path and a misconfiguration here would otherwise be destructive.
#
# CONSEQUENCE OF RUNNING THIS: this produces a dataset whose exact
# train/val/test membership will differ from ALL FOUR previous data
# points (pre-merge baseline, confounded run, full-reversion run,
# drop-brightness run), since none of those had a reproducible shuffle
# either. Going forward, this becomes the new canonical, reproducible
# dataset -- re-running this exact script will always reproduce it
# identically. Treat any of the four historical numbers as informative
# but not directly comparable to whatever a retrain on THIS dataset
# produces; a fresh baseline run is needed before resuming the bean_rust
# investigation.
#
# 3. SPLIT BY SOURCE PHOTO, NOT BY FILE (2026-11): tools/check_leakage.py
#    found ~34% of val/test were augmented copies of train images (same
#    source UUID, same bytes, or a flipped/rotated/channel-swapped copy).
#    Potato was almost entirely leaked, partly because the Kaggle potato
#    set reuses PlantVillage photos, so copies arrive through two sources.
#    Reported test accuracy was 95.3%; on the clean part it was 94.0%.
#
#    Fixed by: pooling every source of a class first, joining files into
#    groups (same UUID, same bytes, or a fingerprint within 2 bits in any
#    orientation; see tools/cropshield_common.py), dropping byte-identical
#    copies, and splitting whole groups 70/15/15. Every file's group and
#    split is written to split_manifest.csv for auditing.
# ======================================================================

import csv
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
import cropshield_common as cc  # noqa: E402

# Windows consoles default to cp1252, which cannot print the summary marks.
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ======================================================
# CONFIG
# ======================================================

BASE_PATH = r"C:\Users\Certified_loner\Desktop\projects\CropShield\CropShield Data\raw_data"

PLANTVILLAGE_PATH  = os.path.join(BASE_PATH, "PlantVillage")
MAIZE_PATH         = os.path.join(BASE_PATH, "Multicrop-Disease-Maiz Disease-Pests and disease")
BEANS_PATH         = os.path.join(BASE_PATH, "Classification", "Classification")

# Kaggle potato dataset — arrived pre-split (train/val/test).
# All three splits are pooled here before re-splitting at 70/15/15
# to prevent Kaggle's original split boundaries from leaking into
# our test set and to keep the source traceable as a separate entry.
KAGGLE_POTATO_PATH = os.path.join(BASE_PATH, "Potato")

# New folder, so the dataset the shipped model (23class_128px_fullaug_beanmerge_v1)
# was trained and tested on stays intact for comparison.
OUTPUT_PATH = r"C:\Users\Certified_loner\Desktop\projects\CropShield\CropShield Data\dataset_classification_grouped"

TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Long-side cap (pixels) applied when copying into dataset_classification.
# 160 gives headroom above the current 128px training target (in case a
# modest resolution bump is tested later without a full raw_data rebuild)
# while staying far below several raw sources' native resolution -- the
# Mendeley bean images average ~4020x3093, which is what actually drove
# dataset_classification.zip to 11GB despite nothing ever training above
# 128px. Applied uniformly to every source, not just the new one, so this
# doesn't recur the next time a dataset gets merged in.
MAX_DIM = 160

RANDOM_SEED = 42

# ======================================================
# DETERMINISTIC, PER-CLASS SEEDING
# ======================================================

def seed_for_class(class_name: str, base_seed: int) -> int:
    """Deterministic seed derived from a class name, stable across
    processes and Python versions. Deliberately NOT using Python's
    built-in hash() -- string hashing is randomized per-process by
    default (PYTHONHASHSEED), so hash(class_name) would silently
    reintroduce the exact non-reproducibility this function exists to
    fix. Per-class (rather than one global seed) means each class's
    shuffle/split is independent of which other classes are present or
    what order they're processed in.
    """
    digest = hashlib.sha256(f"{base_seed}:{class_name}".encode()).hexdigest()
    return int(digest[:8], 16)


def deterministic_shuffle(file_list, class_name):
    """Sort first (removes dependence on os.listdir()'s unordered,
    filesystem-dependent enumeration), then shuffle with a seed derived
    only from the class name and RANDOM_SEED -- fully reproducible
    regardless of run order, OS, or filesystem."""
    file_list = sorted(file_list)
    random.seed(seed_for_class(class_name, RANDOM_SEED))
    random.shuffle(file_list)
    return file_list

# ======================================================
# CLASS NAME STANDARDIZATION
# ======================================================

CLASS_MAPPING = {

    # -------------------------
    # Tomato
    # -------------------------
    "Tomato_healthy": "tomato_healthy",
    "Tomato_Early_blight": "tomato_early_blight",
    "Tomato_Late_blight": "tomato_late_blight",
    "Tomato_Bacterial_spot": "tomato_bacterial_spot",
    "Tomato_Leaf_Mold": "tomato_leaf_mold",
    "Tomato__Target_Spot": "tomato_target_spot",
    "Tomato_Septoria_leaf_spot": "tomato_septoria_leaf_spot",
    "Tomato_mosaic_virus": "tomato_mosaic_virus",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "tomato_spider_mites",
    "Tomato_YellowLeaf__Curl_Virus": "tomato_yellow_leaf_curl_virus",

    # -------------------------
    # Potato
    # -------------------------
    "Potato___healthy": "potato_healthy",
    "Potato___Early_blight": "potato_early_blight",
    "Potato___Late_blight": "potato_late_blight",

    # -------------------------
    # Pepper
    # -------------------------
    "Pepperbell___healthy": "pepperbell_healthy",
    "Pepperbell___Bacterial_spot": "pepperbell_bacterial_spot",

    # -------------------------
    # Maize
    # -------------------------
    "Maize healthy": "maize_healthy",
    "Maize leaf blight": "maize_leaf_blight_or_spot",
    "Maize leaf spot": "maize_leaf_blight_or_spot",
    "Maize Lethal Necrosis": "maize_lethal_necrosis",
    "Maize Rust": "maize_rust",
    "Maize streak virus": "maize_streak_virus"
}

# maize classes to skip
EXCLUDED_CLASSES = {
    "Maize fall armyworm",
    "Maize grasshoper",      # typo in source folder name — single 'p'
    "Maize leaf beetle"
}

# Dedicated mapping for the Kaggle Potato dataset.
# Kept separate because 'healthy' conflicts with bean_healthy
# in the shared CLASS_MAPPING — they are different classes
# from different crops processed by different code paths.
KAGGLE_POTATO_CLASS_MAPPING = {
    "Healthy":      "potato_healthy",
    "Early Blight": "potato_early_blight",
    "Late Blight":  "potato_late_blight",
}

# ======================================================
# WIPE + CREATE OUTPUT FOLDERS
# Path-name safety check before deleting anything, since OUTPUT_PATH is
# an absolute path and a misconfiguration here would otherwise silently
# delete the wrong directory.
# ======================================================

# Two builds at once corrupt each other: the second one's wipe deletes
# files the first is still writing. A crashed build leaves the lock behind;
# delete it by hand once no build_dataset.py process is running.
LOCK_PATH = OUTPUT_PATH + ".building"
if os.path.exists(LOCK_PATH):
    sys.exit(f"Another build seems to be running (found {LOCK_PATH}). "
             f"If none is, delete that file and run again.")
with open(LOCK_PATH, "w") as f:
    f.write(str(os.getpid()))
import atexit
atexit.register(lambda: os.path.exists(LOCK_PATH) and os.remove(LOCK_PATH))

if os.path.exists(OUTPUT_PATH):
    assert "dataset_classification" in OUTPUT_PATH, (
        f"Refusing to wipe {OUTPUT_PATH} -- path does not contain "
        f"'dataset_classification'. Safety check failed; aborting."
    )
    print(f"Removing existing dataset at {OUTPUT_PATH} before rebuild...")
    shutil.rmtree(OUTPUT_PATH)

for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(OUTPUT_PATH, split), exist_ok=True)

# ======================================================
# SOURCE REGISTRY
# Each entry declares how to read the source:
#   "flat"     — single folder of class subfolders (existing sources)
#   "presplit" — has train/val/test subfolders; pool before re-splitting
# ======================================================

FLAT_SOURCES = [
    PLANTVILLAGE_PATH,
    MAIZE_PATH,
]

PRESPLIT_SOURCES = [
    {
        "path":          KAGGLE_POTATO_PATH,
        "splits":        ["Train", "Val", "Test"],
        "label":         "Kaggle-Potato",
        "class_mapping": KAGGLE_POTATO_CLASS_MAPPING,
    },
    {
        "path":          BEANS_PATH,
        "splits":        ["training", "validation", "test"],
        "label":         "Classification",
        "class_mapping": {
            "als":       "bean_angular_leaf_spot",
            "bean_rust": "bean_rust",
            "healthy":   "bean_healthy",
        },
    },
]

summary = {}


# ======================================================
# HELPER — copy a list of files into a split folder
# ======================================================

def copy_files(entries, split_name, class_name):
    """
    Resize (long side capped at MAX_DIM, aspect ratio preserved) and save
    each image into OUTPUT_PATH/<split_name>/<class_name>/, as JPEG
    regardless of source format. Prefixes filenames with the source label
    to avoid collisions when multiple sources contribute to the same class
    folder; a name that is still taken gets a numeric suffix instead of
    silently overwriting (Kaggle potato reuses names across its splits).

    Resizing here -- not at training time -- is what keeps
    dataset_classification a reasonable size to zip and upload. raw_data
    itself is untouched: only the copy is resized.
    """
    dest = os.path.join(OUTPUT_PATH, split_name, class_name)
    os.makedirs(dest, exist_ok=True)
    written = []

    for file_path, source_label in entries:
        safe_label = source_label.replace(" ", "_").replace("-", "_")
        stem       = os.path.splitext(os.path.basename(file_path))[0]
        new_name   = f"{safe_label}__{stem}.jpg"
        n = 2
        while os.path.exists(os.path.join(dest, new_name)):
            new_name = f"{safe_label}__{stem}_{n}.jpg"
            n += 1

        with Image.open(file_path) as img:
            img = img.convert("RGB")  # normalizes palette/RGBA PNGs before JPEG save
            img.thumbnail((MAX_DIM, MAX_DIM), Image.LANCZOS)
            img.save(os.path.join(dest, new_name), "JPEG", quality=87)
        written.append(new_name)
    return written


def list_images(folder):
    return [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]


# ======================================================
# COLLECT  every source, pooled per standardized class
#   flat     — PlantVillage, Maize: class subfolders
#   presplit — Kaggle Potato, Beans: original train/val/test folders are
#              pooled, their split boundaries discarded
# ======================================================

print("\n" + "=" * 50)
print("Collecting sources")
print("=" * 50)

pool = {}   # { standardized_name: [(path, source_label)] }

for source in FLAT_SOURCES:
    if not os.path.exists(source):
        print(f"[MISSING] {source}")
        continue
    source_label = os.path.basename(source)
    for folder_name in sorted(os.listdir(source)):
        folder_path = os.path.join(source, folder_name)
        if not os.path.isdir(folder_path):
            continue
        if folder_name in EXCLUDED_CLASSES:
            print(f"[SKIP]    {folder_name}")
            continue
        if folder_name not in CLASS_MAPPING:
            print(f"[UNMAPPED] {folder_name}")
            continue
        images = list_images(folder_path)
        pool.setdefault(CLASS_MAPPING[folder_name], []).extend((f, source_label) for f in images)
        print(f"[OK]      {folder_name} -> {CLASS_MAPPING[folder_name]}  ({source_label}, {len(images)})")

for source_cfg in PRESPLIT_SOURCES:
    source_path   = source_cfg["path"]
    source_label  = source_cfg["label"]
    src_class_map = source_cfg["class_mapping"]
    if not os.path.exists(source_path):
        print(f"[MISSING] {source_path}")
        continue
    for split_dir in source_cfg["splits"]:
        split_path = os.path.join(source_path, split_dir)
        if not os.path.exists(split_path):
            print(f"[MISSING SPLIT] {split_path}")
            continue
        for folder_name in sorted(os.listdir(split_path)):
            folder_path = os.path.join(split_path, folder_name)
            if not os.path.isdir(folder_path):
                continue
            if folder_name not in src_class_map:
                print(f"[UNMAPPED] {folder_name}  (in {source_label}/{split_dir})")
                continue
            images = list_images(folder_path)
            pool.setdefault(src_class_map[folder_name], []).extend((f, source_label) for f in images)
            print(f"[OK]      {source_label}/{split_dir}/{folder_name} -> "
                  f"{src_class_map[folder_name]}  ({len(images)})")


# ======================================================
# GROUP  files of one class that come from the same source photo
# ======================================================

def md5_of(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def group_files(entries):
    """Returns (kept_entries, group_ids, n_byte_duplicates). Union-find over
    shared UUID, identical bytes and near-identical fingerprints."""
    parent = list(range(len(entries)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    by_uuid, by_md5, hashes, dupes = {}, {}, [], set()
    for i, (path, _) in enumerate(entries):
        u = cc.source_uuid(os.path.basename(path))
        if u:
            union(i, by_uuid.setdefault(u, i))
        m = md5_of(path)
        if m in by_md5:
            dupes.add(i)  # byte-identical: adds nothing but weight
        union(i, by_md5.setdefault(m, i))
        hashes.append(cc.fingerprint(path, max_dim=MAX_DIM))

    # One bit looser than check_leakage.py: grouping two look-alikes costs
    # nothing, but a missed copy leaks across the split.
    for i, near in enumerate(cc.near_copies(hashes, bits=cc.NEAR_COPY_BITS + 1)):
        for j in near:
            if j > i:
                union(i, int(j))

    kept = [i for i in range(len(entries)) if i not in dupes]
    return [entries[i] for i in kept], [find(i) for i in kept], len(dupes)


def split_groups(group_ids, class_name):
    """Shuffle whole groups with the per-class seed, then place each group
    by where its middle falls in the running file count (70% / 85% cuts).
    Returns one split name per file."""
    sizes = {}
    for g in group_ids:
        sizes[g] = sizes.get(g, 0) + 1
    order = deterministic_shuffle(list(sizes), class_name)
    total, running, split_of = len(group_ids), 0, {}
    for g in order:
        mid = (running + sizes[g] / 2) / total
        split_of[g] = "train" if mid < TRAIN_SIZE else "val" if mid < TRAIN_SIZE + VAL_SIZE else "test"
        running += sizes[g]
    return [split_of[g] for g in group_ids]


print("\n" + "=" * 50)
print("Grouping by source photo and splitting")
print("=" * 50)

manifest = []
for class_name in sorted(pool):
    # Sorted, so grouping and group ids never depend on listdir order.
    entries = sorted(pool[class_name])
    if not entries:
        print(f"[EMPTY]   {class_name}")
        continue
    kept, group_ids, n_dupes = group_files(entries)
    splits = split_groups(group_ids, class_name)

    counts = {"train": 0, "val": 0, "test": 0}
    for split_name in counts:
        chosen = [(e, g) for e, g, s in zip(kept, group_ids, splits) if s == split_name]
        names = copy_files([e for e, _ in chosen], split_name, class_name)
        for ((path, source_label), g), name in zip(chosen, names):
            manifest.append((split_name, class_name, f"{class_name}:{g}", source_label,
                             name, os.path.relpath(path, BASE_PATH)))
        counts[split_name] = len(chosen)
    summary[class_name] = counts
    print(f"[OK]      {class_name}  files={len(entries)}  byte_dupes_dropped={n_dupes}  "
          f"groups={len(set(group_ids))}  -> train={counts['train']} val={counts['val']} test={counts['test']}")

with open(os.path.join(OUTPUT_PATH, "split_manifest.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["split", "class", "group", "source", "file", "raw_path"])
    w.writerows(sorted(manifest))

# Last step: drop photos a source filed under two classes; their label
# cannot be trusted (see tools/drop_label_conflicts.py).
print("\n" + "=" * 50)
print("Dropping photos filed under two classes")
print("=" * 50)
from drop_label_conflicts import drop_conflicts
for rel in drop_conflicts(OUTPUT_PATH):
    split_name, class_name = rel.split(os.sep)[:2]
    summary[class_name][split_name] -= 1

# ======================================================
# SUMMARY
# ======================================================

WATCH_CLASSES = {"potato_healthy", "bean_rust", "bean_angular_leaf_spot", "maize_leaf_blight_or_spot"}

print("\n" + "=" * 60)
print("DATASET SUMMARY")
print("=" * 60)
print(f"{'Class':<40} {'Train':>7} {'Val':>7} {'Test':>7} {'Total':>8}  Flag")
print("-" * 60)

for class_name, counts in sorted(summary.items()):
    total = counts["train"] + counts["val"] + counts["test"]
    flag  = "⚠" if class_name in WATCH_CLASSES else ""
    print(
        f"{class_name:<40}"
        f"{counts['train']:>7}"
        f"{counts['val']:>7}"
        f"{counts['test']:>7}"
        f"{total:>8}  {flag}"
    )

print("=" * 60)
print("\nDataset build complete.")
print(f"Output → {OUTPUT_PATH}")
print("\nThis build is fully reproducible: re-running this exact script")
print("against the same raw_data source folders will always regenerate")
print("an identical train/val/test split. Check it with:")
print('  python tools/check_leakage.py --data "CropShield Data/dataset_classification_grouped"')
