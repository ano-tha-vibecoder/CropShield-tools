"""Calibrate the decision-policy thresholds on the validation set (spec section 4). Run on Colab.

    python tools/calibrate.py --export export/ --data "CropShield Data/dataset_classification" --variant int8

Without TensorFlow, reuse cached probabilities (held-out half reports the result):

    python tools/calibrate.py --export export/ --probs export/test_probs.npz --variant fp16
    # drop test images that are copies of train images (tools/check_leakage.py):
    python tools/calibrate.py --export export/ --probs export/test_probs.npz --variant fp16         --exclude export/leakage_report_test_mask.npy

Writes export/policy_config.json (copy it to app/assets/model/) and
appends a calibration section to export/parity_report.txt.

Method:
  1. Run the shipped variant over val. Check calibration (ECE, 15 bins).
  2. Fit a temperature T by grid search on val NLL (T=1 means no change).
  3. Apply the crop mask using each image's TRUE crop (the farmer picks it).
  4. high  = lowest threshold where accepted predictions are >= 98% correct.
     low   = lowest threshold where the Medium band [low, high) is >= 80% correct.
     healthy_high = lowest threshold where "Healthy" calls at or above it are
                    >= 99% truly healthy (stricter bar, rule 4).
  5. Clamp to field floors (HIGH_FLOOR, LOW_FLOOR, HEALTHY_FLOOR) and keep
     low < high, so the Medium band always exists.
The val set shares the training data's lab domain, so these numbers are
optimistic for farm photos (lab accuracy is already 95% at a top-1 of
0.30, which once collapsed the bands to high == low == 0.30). Re-run with --data pointing at the field
validation set once it exists (weeks 8-9) and prefer those thresholds.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cropshield_common as cc  # noqa: E402

# Lab photos are cleaner than farm photos, so never trust the lab curve
# below these. LOW_FLOOR is above chance for every crop (bean: 3 classes).
HIGH_FLOOR = 0.70
LOW_FLOOR = 0.45
HEALTHY_FLOOR = 0.90


def ece(probs, truth, bins=15):
    conf = probs.max(1)
    correct = probs.argmax(1) == truth
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def scaled(probs, t):
    return np.stack([cc.apply_temperature(p, t) for p in probs])


def lowest_threshold(scores, ok, target, grid):
    """Lowest t such that mean(ok[scores >= t]) >= target (with >= 20 samples)."""
    for t in grid:
        m = scores >= t
        if m.sum() >= 20 and ok[m].mean() >= target:
            return float(t), float(m.mean())
    return float(grid[-1]), float((scores >= grid[-1]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", default="export")
    ap.add_argument("--data", help="root holding val/<class>/ (or field/<class>/)")
    ap.add_argument("--probs", help="cached .npz with truth, labels and one array per variant; "
                    "fits on one half, reports on the other")
    ap.add_argument("--exclude", help=".npy boolean mask over the --probs rows to drop, e.g. "
                    "export/leakage_report_test_mask.npy from check_leakage.py")
    ap.add_argument("--split", default="val")
    ap.add_argument("--variant", default="fp32")
    args = ap.parse_args()

    labels = [l.strip() for l in open(os.path.join(args.export, "labels.txt"), encoding="utf-8") if l.strip()]
    if args.probs:
        cached = np.load(args.probs)
        assert [str(x) for x in cached["labels"]] == labels, "cached labels differ from labels.txt"
        all_probs, all_truth = cached[args.variant].astype(np.float64), cached["truth"]
        tag = ""
        if args.exclude:
            # Near-copies of training images make the model look surer than it is.
            keep = ~np.load(args.exclude)
            all_probs, all_truth = all_probs[keep], all_truth[keep]
            tag = ", train look-alikes removed"
        order = np.random.default_rng(0).permutation(len(all_truth))
        fit, held = order[: len(order) // 2], order[len(order) // 2:]
        probs, truth = all_probs[fit], all_truth[fit]
        report_probs, report_truth = all_probs[held], all_truth[held]
        source = f"{os.path.basename(args.probs)} half A ({len(fit)} images{tag}), variant {args.variant}"
    elif args.data:
        run = cc.tflite_runner(os.path.join(args.export, f"cropshield_{args.variant}.tflite"))
        items = cc.list_images(os.path.join(args.data, args.split))
        probs = np.stack([run(cc.reference_preprocess(cc.load_rgb(p))) for p, _ in items])
        truth = np.array([labels.index(c) for _, c in items])
        report_probs, report_truth = probs, truth
        source = f"{args.split} ({len(items)} images), variant {args.variant}"
    else:
        ap.error("pass --data or --probs")

    temps = np.round(np.arange(0.5, 3.01, 0.05), 2)

    def nll(t):
        s = scaled(probs, t)
        return float(-np.mean(np.log(np.clip(s[np.arange(len(truth)), truth], 1e-12, 1))))

    best_t = float(min(temps, key=nll))
    ece_before, ece_after = ece(probs, truth), ece(scaled(probs, best_t), truth)

    # crop-masked top-1 under the fitted temperature
    top_p, top_ok, top_label, true_label = [], [], [], []
    for pr, t in zip(probs, truth):
        crop = cc.crop_of(labels[t])
        names, sub = cc.crop_mask(cc.apply_temperature(pr, best_t), labels, crop)
        k = int(np.argmax(sub))
        top_p.append(sub[k])
        top_ok.append(names[k] == labels[t])
        top_label.append(names[k])
        true_label.append(labels[t])
    top_p, top_ok = np.array(top_p), np.array(top_ok)
    healthy_pred = np.array([cc.is_healthy(l) for l in top_label])
    healthy_true = np.array([cc.is_healthy(l) for l in true_label])

    grid = np.round(np.arange(0.05, 0.996, 0.01), 2)
    dis = ~healthy_pred
    high, high_cov = lowest_threshold(top_p[dis], top_ok[dis], 0.98, grid)
    high = max(high, HIGH_FLOOR)
    healthy_high, h_cov = lowest_threshold(top_p[healthy_pred], healthy_true[healthy_pred], 0.99, grid)
    healthy_high = max(healthy_high, high + 0.02, HEALTHY_FLOOR)  # always stricter than any disease

    low = high
    for t in grid[grid < high][::-1]:
        m = (top_p >= t) & (top_p < high)
        if m.sum() >= 20 and top_ok[m].mean() < 0.80:
            break
        low = float(t)
    low = round(float(np.clip(low, LOW_FLOOR, high - 0.05)), 2)

    cfg = {
        "temperature": best_t,
        "high": high,
        "low": low,
        "healthy_high": round(healthy_high, 2),
        "watch_threshold": 0.20,
        "pair_min_second": 0.10,
        "calibrated_on": source,
    }
    with open(os.path.join(args.export, "policy_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    # report what the policy does on this split
    probs, truth = report_probs, report_truth
    outcomes = [cc.decide(pr, labels, cc.crop_of(labels[t]), cfg) for pr, t in zip(probs, truth)]
    bands = np.array([o["band"] for o in outcomes])
    answered = bands != "low"
    ok = np.array([o["top1"] == labels[t] for o, t in zip(outcomes, truth)])
    dch = np.array([(not cc.is_healthy(labels[t])) and cc.is_healthy(o["top1"])
                    and o["outcome"] == "diagnosis" for o, t in zip(outcomes, truth)])
    diseased = np.array([not cc.is_healthy(labels[t]) for t in truth])

    lines = [
        "", f"[calibration] {cfg['calibrated_on']}; report on {len(truth)} images",
        f"ECE before {ece_before:.4f}, after T={best_t}: {ece_after:.4f}",
        f"thresholds: high {high} (covers {high_cov:.1%} of disease calls), low {low}, "
        f"healthy_high {cfg['healthy_high']} (covers {h_cov:.1%} of healthy calls)",
        "bands: " + ", ".join(f"{b} {np.mean(bands == b):.1%}" for b in ("high", "medium", "low")),
        f"accuracy of non-Low results: {ok[answered].mean():.4f}",
        f"diseased shown as plain Healthy: {dch[diseased].mean():.2%} (provisional gate <= 2%)",
    ]
    print("\n".join(lines))
    with open(os.path.join(args.export, "parity_report.txt"), "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
