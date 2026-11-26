"""Remove photos that a source dataset filed under two different classes.

The maize source data contains the same photo (byte-identical, or flipped /
rotated) under both leaf blight and streak virus. Grouping in
build_dataset.py works within one class, so such a photo can sit in train
under one label and in test under the other. The label of either copy is
untrustworthy, so every copy is dropped.

Compares classes of the same crop only: sampled cross-crop matches were
all different photos.

build_dataset.py calls drop_conflicts() as its last step. Run it alone on
an existing build (same result, no rebuild):

    python tools/drop_label_conflicts.py "CropShield Data/dataset_classification_grouped"

Writes label_conflicts.csv next to split_manifest.csv and removes the
dropped files from both the folders and the manifest.
"""
import csv
import hashlib
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cropshield_common as cc  # noqa: E402

SPLITS = ("train", "val", "test")


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def find_conflicts(root):
    """Returns {relative path: reason} for every file with a copy in
    another class of the same crop."""
    files = []  # (relpath, class)
    for s in SPLITS:
        for path, c in cc.list_images(os.path.join(root, s)):
            files.append((os.path.relpath(path, root), c))
    files.sort()

    bad = {}
    by_md5 = defaultdict(list)
    for i, (rel, c) in enumerate(files):
        by_md5[_md5(os.path.join(root, rel))].append(i)
    for idx in by_md5.values():
        if len({files[i][1] for i in idx}) > 1:
            for i in idx:
                bad[files[i][0]] = "same bytes in another class"

    by_crop = defaultdict(list)
    for i, (_, c) in enumerate(files):
        by_crop[c.split("_")[0]].append(i)
    for crop, idx in sorted(by_crop.items()):
        if len({files[i][1] for i in idx}) < 2:
            continue
        hashes = [cc.fingerprint(os.path.join(root, files[i][0])) for i in idx]
        fine = {}

        def fine_of(k):
            if k not in fine:
                fine[k] = cc.fine_fingerprint(os.path.join(root, files[idx[k]][0]))
            return fine[k]

        for a, near in enumerate(cc.near_copies(hashes)):
            for b in near:
                b = int(b)
                if b <= a or files[idx[a]][1] == files[idx[b]][1]:
                    continue
                if cc.is_copy(fine_of(a), fine_of(b)):
                    for k, other in ((a, b), (b, a)):
                        bad.setdefault(files[idx[k]][0],
                                       f"look-alike of {files[idx[other]][0]}")
        print(f"  {crop}: checked {len(idx)} files")
    return bad


def drop_conflicts(root):
    bad = find_conflicts(root)
    for rel in bad:
        os.remove(os.path.join(root, rel))

    manifest = os.path.join(root, "split_manifest.csv")
    if os.path.exists(manifest):
        with open(manifest, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        keep = [rows[0]] + [r for r in rows[1:]
                            if os.path.join(r[0], r[1], r[4]) not in bad]
        with open(manifest, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(keep)

    with open(os.path.join(root, "label_conflicts.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "reason"])
        w.writerows(sorted(bad.items()))

    per = defaultdict(int)
    for rel in bad:
        s, c = rel.split(os.sep)[:2]
        per[(c, s)] += 1
    print(f"Dropped {len(bad)} photos filed under two classes:")
    for (c, s), n in sorted(per.items()):
        print(f"  {c:<32} {s:<5} {n}")
    return bad


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    drop_conflicts(sys.argv[1])
