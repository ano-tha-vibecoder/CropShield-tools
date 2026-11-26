"""Find val/test images that are copies of a train image, and re-score the
model on the clean part of the test set.

Two images count as the same source when any of these match:
  * the UUID in the filename (PlantVillage / Kaggle potato augmentations
    keep the source UUID: ..._new30degFlipTB, ..._newGGR, ...)
  * the file bytes (MD5)
  * a perceptual hash that ignores flips, 90-degree turns and channel
    swaps (cropshield_common.fingerprint), within --hamming bits, confirmed
    by a finer 16x16 hash (cropshield_common.is_copy).

build_dataset.py groups files by the same rules, so a fresh build should
report ~0%. --probs is optional (only for the old split's cached scores).

    python tools/check_leakage.py --data "CropShield Data/dataset_classification" \
        --probs export/test_probs.npz --variant fp16
"""
import argparse
import hashlib
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import cropshield_common as cc  # noqa: E402

SPLITS = ("train", "val", "test")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--probs", help="test_probs.npz from parity_check.py")
    ap.add_argument("--variant", default="fp16")
    ap.add_argument("--hamming", type=int, default=cc.NEAR_COPY_BITS)
    ap.add_argument("--out", default="export/leakage_report.txt")
    args = ap.parse_args()

    items = {s: cc.list_images(os.path.join(args.data, s)) for s in SPLITS}
    feats = {}
    for s in SPLITS:
        rows = []
        for i, (p, cls) in enumerate(items[s]):
            rows.append((cc.source_uuid(os.path.basename(p)), md5(p), cc.fingerprint(p)))
            if i % 5000 == 0:
                print(f"{s}: {i}/{len(items[s])}", flush=True)
        feats[s] = rows

    train_uuid = {u for u, _, _ in feats["train"] if u}
    train_md5 = {m for _, m, _ in feats["train"]}
    train_hashes = [h for _, _, h in feats["train"]]
    fine_cache = {}

    def fine(path):
        if path not in fine_cache:
            fine_cache[path] = cc.fine_fingerprint(path)
        return fine_cache[path]

    def confirmed(query_path, hits):
        """8x8 hits are candidates; a 16x16 comparison decides."""
        q = fine(query_path)
        return any(cc.is_copy(q, fine(items["train"][int(j)][0])) for j in hits)
    lines = []
    log = lambda s="": (print(s), lines.append(s))
    leaked = {}
    for s in ("val", "test"):
        flags, why = [], Counter()
        near = cc.near_copies(train_hashes, [h for _, _, h in feats[s]], bits=args.hamming)
        for (path, _), (u, m, _), hits in zip(items[s], feats[s], near):
            r = ("uuid" if u and u in train_uuid else
                 "bytes" if m in train_md5 else
                 "phash" if len(hits) and confirmed(path, hits) else None)
            flags.append(r is not None)
            if r:
                why[r] += 1
        leaked[s] = np.array(flags)
        n = len(flags)
        log(f"{s}: {sum(flags)}/{n} ({sum(flags) / n * 100:.1f}%) have a copy in train  {dict(why)}")
        per = Counter(cls for (_, cls), f in zip(items[s], flags) if f)
        tot = Counter(cls for _, cls in items[s])
        for cls in sorted(tot):
            if per[cls]:
                log(f"    {cls:32s} {per[cls]:5d}/{tot[cls]:5d}")

    # same-source groups split between val and test also inflate calibration
    vt = {u for u, _, _ in feats["val"] if u} & {u for u, _, _ in feats["test"] if u}
    log(f"\nsource UUIDs present in both val and test: {len(vt)}")

    if args.probs:
        z = np.load(args.probs)
        assert len(z["truth"]) == len(items["test"]), "npz rows do not match the test folder"
        pred = z[args.variant].argmax(1)
        ok = pred == z["truth"]
        lk = leaked["test"]
        log(f"\n{args.variant} test accuracy")
        log(f"  all        {ok.mean() * 100:.2f}%  (n={len(ok)})")
        if lk.any():
            log(f"  leaked     {ok[lk].mean() * 100:.2f}%  (n={lk.sum()})")
        if (~lk).any():
            log(f"  clean      {ok[~lk].mean() * 100:.2f}%  (n={(~lk).sum()})")
            labels = [str(x) for x in z["labels"]]
            log("  clean, per class:")
            for c, name in enumerate(labels):
                sel = (~lk) & (z["truth"] == c)
                if sel.any():
                    log(f"    {name:32s} {ok[sel].mean() * 100:6.2f}%  (n={sel.sum()})")
        np.save(os.path.splitext(args.out)[0] + "_test_mask.npy", lk)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
