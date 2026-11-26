"""Evaluate the shipped model + decision policy on the field validation set (spec section 8).

    python tools/field_eval.py --export export/ --field "CropShield Data/field_validation" --variant int8

--field holds <class_name>/<photo>.jpg, labelled by the agronomist and never
used for training. Photos go through the same preprocessing as the app's
gallery path (whole photo squashed); pass --square 0.8 to mimic the camera
framing box instead. Writes export/field_report.txt and field_results.csv.
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cropshield_common as cc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="export")
    ap.add_argument("--field", required=True)
    ap.add_argument("--variant", default="fp32")
    ap.add_argument("--square", type=float, default=None)
    args = ap.parse_args()

    labels = [l.strip() for l in open(os.path.join(args.export, "labels.txt"), encoding="utf-8") if l.strip()]
    cfg = cc.load_policy(os.path.join(args.export, "policy_config.json"))
    run = cc.tflite_runner(os.path.join(args.export, f"cropshield_{args.variant}.tflite"))
    items = cc.list_images(args.field)
    unknown = sorted({c for _, c in items} - set(labels))
    if unknown:
        sys.exit(f"Folder names not in labels.txt: {unknown}")

    stats = defaultdict(lambda: defaultdict(int))
    rows = []
    for path, cls in items:
        crop = cc.crop_of(cls)
        probs = run(cc.reference_preprocess(cc.load_rgb(path), args.square))
        d = cc.decide(probs, labels, crop, cfg)
        s = stats[crop]
        s["n"] += 1
        s["top1_ok"] += d["top1"] == cls
        s[d["band"]] += 1
        if d["band"] != "low":
            s["answered"] += 1
            s["answered_ok"] += d["top1"] == cls
        if not cc.is_healthy(cls):
            s["diseased"] += 1
            s["dis_as_healthy"] += cc.is_healthy(d["top1"]) and d["outcome"] == "diagnosis" and d["band"] != "low"
        rows.append([os.path.relpath(path, args.field), cls, d["top1"], f"{d['top1_prob']:.4f}",
                     d["band"], d["outcome"], d["watch_for"] or ""])

    lines = [f"Field evaluation: {len(items)} photos, variant {args.variant}, "
             f"{'camera box ' + str(args.square) if args.square else 'gallery squash'}",
             f"{'crop':12s}{'n':>6s}{'top-1':>9s}{'non-Low acc':>13s}{'Low rate':>10s}{'dis->healthy':>14s}"]
    total = defaultdict(int)
    for crop, s in sorted(stats.items()):
        for k, v in s.items():
            total[k] += v
        lines.append(f"{crop:12s}{s['n']:6d}{s['top1_ok'] / s['n']:9.1%}"
                     f"{s['answered_ok'] / max(s['answered'], 1):13.1%}{s['low'] / s['n']:10.1%}"
                     f"{s['dis_as_healthy'] / max(s['diseased'], 1):14.1%}")
    gate = total["answered_ok"] / max(total["answered"], 1)
    lines.append(f"\nAll crops: non-Low accuracy {gate:.1%} (provisional pilot gate >= 75%) -> "
                 f"{'PASS' if gate >= 0.75 else 'FAIL'}")
    print("\n".join(lines))
    with open(os.path.join(args.export, "field_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.export, "field_results.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "true_label", "top1", "top1_prob", "band", "outcome", "watch_for"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
