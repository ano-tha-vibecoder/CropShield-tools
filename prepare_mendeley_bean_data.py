"""
prepare_mendeley_bean_data.py  (v2 -- corrected against the real build_dataset.py)

Stage the Mendeley "High-Resolution Dataset of Common Bean Leaf Diseases
in Bangladesh" (DOI 10.17632/89c9r5m2gx.1) for ingestion by CropShield's
existing build_dataset.py -- WITHOUT modifying build_dataset.py at all.

WHY THIS VERSION IS DIFFERENT FROM THE EARLIER ONE
----------------------------------------------------
The earlier version guessed at a generic flat <root>/<canonical_class>/
raw-source layout. Now that build_dataset.py itself is available, the
actual mechanism is clear and simpler:

  BEANS_PATH = raw_data\\Classification\\Classification is registered in
  PRESPLIT_SOURCES with splits ["training", "validation", "test"] and
  class_mapping {"als": "bean_angular_leaf_spot", "bean_rust": "bean_rust",
  "healthy": "bean_healthy"}.

  build_dataset.py's own logic for PRESPLIT_SOURCES POOLS all three split
  subfolders together per class, THEN re-splits at 70/15/15 with a fresh
  deterministic per-class shuffle. The original training/validation/test
  boundaries are explicitly discarded (same treatment as the Kaggle potato
  source) -- so it does not matter which of the three subfolders new raw
  images are dropped into. This script drops everything into "training"
  purely as an arbitrary, consistent choice.

  This means: NO changes to build_dataset.py, NO new source-registry
  entry, NO separate split logic in this script. Just copy files into
  the existing raw class folders using the SOURCE-SPECIFIC lowercase
  names ("als", "bean_rust", "healthy") build_dataset.py already expects
  there -- NOT the standardized CropShield-wide names ("bean_healthy"
  etc.), which only get applied by build_dataset.py's own class_mapping
  during pooling. The earlier version of this script had this wrong.

IMPORTANT CONSEQUENCE -- read before running build_dataset.py after this:
---------------------------------------------------------------------------
Because build_dataset.py pools the WHOLE per-class image list (old +
newly added) and re-shuffles it with a seed that depends on the class
name but not on list length, adding these images changes which SPECIFIC
non-Mendeley images land in train/val/test too -- not just where the new
ones go. The train/val/test split for bean_angular_leaf_spot, bean_rust,
and bean_healthy will differ from classification_report.txt's current
numbers even for images that were already there. This is expected and
consistent with this pipeline's own documented behavior (see the
"CONSEQUENCE OF RUNNING THIS" comment at the top of build_dataset.py) --
a fresh baseline evaluation is the correct next step, not a discrepancy
to debug.

Because of this, evaluate the retrained model's bean_rust /
bean_angular_leaf_spot recall two ways, not one:
  1. On the full new test set (aggregate check).
  2. On ONLY the test images whose filename does NOT contain
     "mendeley_bd_" (provenance-tag-filtered) -- improvement here means
     the merge taught real disease features; improvement only on (1)
     means the model likely learned the Mendeley capture-day artifact
     instead (see learnings-and-bugs.md for the day-of-capture confound
     this dataset carries).

BEFORE RUNNING
--------------
1. Extract the Mendeley zip so SOURCE_ROOT below points at it.
2. Run this script. It's idempotent -- filenames get a mendeley_bd_
   prefix, so re-running never double-copies or collides with the
   original (unprefixed) raw images already in those folders.
3. Then run build_dataset.py exactly as-is -- no edits needed.
"""

import csv
import sys
from datetime import datetime, timezone
from pathlib import Path
import shutil

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

SOURCE_ROOT = Path(r"C:\Users\Certified_loner\Desktop\projects\CropShield\Bean Leaf Disease Original Image")
# ^ Confirmed real top-level folder name from the zip -- adjust only the
# parent folders if you extracted it somewhere else.

# build_dataset.py's actual BEANS_PATH -- confirmed from the script itself:
BEANS_PATH = Path(r"C:\Users\Certified_loner\Desktop\projects\CropShield\CropShield Data\raw_data\Classification\Classification")

# Which of BEANS_PATH's three split subfolders to drop new files into.
# Arbitrary -- build_dataset.py pools all three before re-splitting, so
# it makes zero difference to the final result which one is used.
DROP_SPLIT = "training"

# Map: Mendeley's folder name -> build_dataset.py's SOURCE-SPECIFIC raw
# class folder name for beans (lowercase, NOT the standardized
# "bean_angular_leaf_spot" style name -- that translation happens inside
# build_dataset.py's own class_mapping during pooling).
CLASS_FOLDER_MAP = {
    "Angular Leaf Spot": "als",
    "Rust": "bean_rust",
    "Fresh Leaf": "healthy",
    # Deliberately not mapped (taxonomy-expansion decision deferred):
    # "Anthracnose": None,
    # "Mosaic Virus": None,
}

INCLUDE_CLASSES = ["als", "bean_rust", "healthy"]

# Known published per-class counts (from the dataset's own description) --
# sanity check on the SOURCE folder only, unaffected by the destination fix.
EXPECTED_COUNTS = {
    "Angular Leaf Spot": 635,
    "Rust": 625,
    "Fresh Leaf": 620,
    "Anthracnose": 671,
    "Mosaic Virus": 629,
}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".JPG", ".JPEG"}
PROVENANCE_PREFIX = "mendeley_bd_"
PROVENANCE_TAG = "mendeley_89c9r5m2gx_v1"


def sanity_check_paths():
    if not SOURCE_ROOT.exists():
        sys.exit(f"SOURCE_ROOT does not exist: '{SOURCE_ROOT}'. Extract the zip there or fix the path.")
    if not BEANS_PATH.exists():
        sys.exit(
            f"BEANS_PATH does not exist: '{BEANS_PATH}'. This should already exist "
            "(it's your existing raw beans source) -- check the path matches build_dataset.py exactly."
        )


def stage_class(src_folder_name: str, raw_class_name: str, manifest_rows: list) -> int:
    src_dir = SOURCE_ROOT / src_folder_name
    if not src_dir.exists():
        print(f"WARNING: expected source folder '{src_dir}' not found -- check CLASS_FOLDER_MAP.")
        return 0

    images = sorted(p for p in src_dir.iterdir() if p.suffix in VALID_EXTENSIONS)

    expected = EXPECTED_COUNTS.get(src_folder_name)
    if expected is not None and len(images) != expected:
        print(
            f"WARNING: '{src_folder_name}' has {len(images)} images, expected {expected}. "
            "Extraction may be incomplete -- verify before trusting this run."
        )

    dest_dir = BEANS_PATH / DROP_SPLIT / raw_class_name
    if not dest_dir.exists():
        print(
            f"WARNING: '{dest_dir}' doesn't exist yet -- expected it to already contain "
            f"original '{raw_class_name}' images. Creating it anyway, but double-check "
            "the class folder name is right (als / bean_rust / healthy)."
        )
    dest_dir.mkdir(parents=True, exist_ok=True)

    copied = skipped = 0
    for img in images:
        dest_path = dest_dir / f"{PROVENANCE_PREFIX}{img.name}"
        if dest_path.exists():
            skipped += 1
            continue
        shutil.copy2(img, dest_path)
        manifest_rows.append({
            "raw_class_name": raw_class_name,
            "source_dataset": PROVENANCE_TAG,
            "original_filename": img.name,
            "staged_filename": dest_path.name,
            "date_staged": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        copied += 1

    print(f"{src_folder_name} -> {dest_dir}: copied {copied}, skipped (already staged) {skipped}")
    return copied


def write_manifest(manifest_rows: list):
    if not manifest_rows:
        print("No new files staged -- manifest not written.")
        return
    # Written next to BEANS_PATH, not inside training/validation/test --
    # build_dataset.py only ever looks inside those three named
    # subfolders, so a stray CSV here is never picked up as image data.
    manifest_path = BEANS_PATH / "mendeley_provenance_manifest.csv"
    write_header = not manifest_path.exists()
    with open(manifest_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        if write_header:
            writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"\nProvenance manifest updated: {manifest_path} (+{len(manifest_rows)} rows)")


def main():
    sanity_check_paths()
    manifest_rows = []
    total = 0
    for src_folder_name, raw_class_name in CLASS_FOLDER_MAP.items():
        if raw_class_name is None or raw_class_name not in INCLUDE_CLASSES:
            continue
        total += stage_class(src_folder_name, raw_class_name, manifest_rows)
    write_manifest(manifest_rows)
    print(f"\nTotal images staged this run: {total}")
    print(
        "\nNext step: run build_dataset.py exactly as-is -- no changes needed. "
        "It will pool these alongside the existing als/bean_rust/healthy images "
        "and produce a fresh deterministic train/val/test split for those three "
        "classes only; every other class is untouched."
    )


if __name__ == "__main__":
    main()
