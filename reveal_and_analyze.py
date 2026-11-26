"""
reveal_and_analyze.py

Run this AFTER every image has a severity value filled in, not before.
Merges your tags with blind_key.csv (the hidden true/predicted labels)
and cross-tabulates severity, quality flags, and your independent
human_guess against which pool each image actually came from --
misclassified vs. control -- plus against the actual true/predicted
labels themselves.

This is the reveal step. Everything before this point should have been
done blind.
"""

import pandas as pd

BLIND_AUDIT_DIR = "blind_audit"

TRUE_VALUES = {"true", "yes", "y", "1"}
BOOL_FLAG_COLUMNS = ["blurry", "poor_lighting", "cluttered_background", "bad_framing"]


def normalize_tags(tags: pd.DataFrame) -> pd.DataFrame:
    """
    Hand-typed (or tool-exported, but still worth normalizing) tags can
    have inconsistent capitalization. Normalize before any comparison,
    or the crosstabs below will silently undercount without any error
    to flag it.
    """
    tags = tags.copy()
    for col in BOOL_FLAG_COLUMNS:
        tags[col] = tags[col].astype(str).str.strip().str.lower().isin(TRUE_VALUES)
    tags["severity"] = tags["severity"].astype(str).str.strip().str.lower()
    tags["human_guess"] = tags["human_guess"].astype(str).str.strip().str.lower()
    return tags


def main():
    key = pd.read_csv(f"{BLIND_AUDIT_DIR}/blind_key.csv")
    # keep_default_na=False is deliberate: pandas' default NA-detection
    # treats the literal string "None" (capital N) as missing data and
    # silently converts it to NaN -- which collides with "none" being a
    # legitimate severity category someone might naturally capitalize.
    # Read everything as raw text and handle blank-cell detection below
    # instead of trusting pandas to guess.
    tags = pd.read_csv(f"{BLIND_AUDIT_DIR}/tagging_template.csv", keep_default_na=False, dtype=str)
    tags = normalize_tags(tags)

    df = key.merge(tags, on="anon_filename", how="left")

    missing = df[df["severity"] == ""]
    if len(missing) > 0:
        print(f"WARNING: {len(missing)} images not yet tagged (missing 'severity'):")
        print(missing["anon_filename"].tolist()[:10], "..." if len(missing) > 10 else "")
        print("Finish tagging before trusting the breakdown below.\n")

    print("=" * 70)
    print("Severity distribution: misclassified vs. control")
    print("(if misclassified skews toward 'none'/'early' relative to")
    print(" control, that's evidence for H1 -- genuine visual ambiguity)")
    print("=" * 70)
    print(pd.crosstab(df["pool"], df["severity"], normalize="index").round(2))

    print("\n" + "=" * 70)
    print("Quality flag rates: misclassified vs. control")
    print("(if these run higher in misclassified than control, that's")
    print(" evidence for H2/H2b -- capture-condition confound)")
    print("=" * 70)
    for flag in BOOL_FLAG_COLUMNS:
        print(f"\n{flag}:")
        print(df.groupby("pool")[flag].mean().round(2))

    # human_guess is an INDEPENDENT call, made blind to true_label,
    # predicted_label, and pool -- so it can be validated two separate
    # ways rather than one. Both matter and mean different things:
    #
    #   agrees with true_label   -> the blind reviewer thinks the filed
    #                                label is right, regardless of what
    #                                the model did
    #   agrees with predicted_label (and NOT true_label) -> the blind
    #                                reviewer independently reached the
    #                                SAME conclusion as the model's
    #                                "error" -- meaning the model's call
    #                                may not have been unreasonable
    print("\n" + "=" * 70)
    print("Does your independent guess agree with the actual true_label?")
    print("(low agreement on misclassified vs. high on control suggests")
    print(" these images are genuinely hard, or the ground truth itself")
    print(" is questionable -- severity below tells you which)")
    print("=" * 70)
    df["guess_matches_true"] = df["human_guess"] == df["true_label"]
    print(df.groupby("pool")["guess_matches_true"].mean().round(2))

    print("\n" + "=" * 70)
    print("On MISCLASSIFIED images only: does your guess agree with what")
    print("the MODEL predicted, rather than the filed true_label?")
    print("(high agreement here + severe/moderate severity is the")
    print(" strongest signal for H3 -- the filed label may be the one")
    print(" that's wrong, not the model)")
    print("=" * 70)
    misclass_only = df[df["pool"] == "misclassified"].copy()
    misclass_only["guess_matches_predicted"] = (
        misclass_only["human_guess"] == misclass_only["predicted_label"]
    )
    misclass_only["guess_matches_true"] = misclass_only["human_guess"] == misclass_only["true_label"]
    misclass_only["guess_matches_neither"] = ~(
        misclass_only["guess_matches_predicted"] | misclass_only["guess_matches_true"]
    )
    print(f"  agrees with predicted_label (not true_label): "
          f"{(misclass_only['guess_matches_predicted'] & ~misclass_only['guess_matches_true']).mean():.2f}")
    print(f"  agrees with true_label:                       {misclass_only['guess_matches_true'].mean():.2f}")
    print(f"  agrees with neither (or answered 'unsure'):    {misclass_only['guess_matches_neither'].mean():.2f}")

    print("\n" + "=" * 70)
    print("Severity, cross-referenced with which label your guess matched")
    print("(misclassified pool only -- this is the real H1 vs H3 split)")
    print("=" * 70)
    def verdict(row):
        if row["guess_matches_predicted"] and not row["guess_matches_true"]:
            return "agrees_with_model"
        if row["guess_matches_true"]:
            return "agrees_with_filed_label"
        return "agrees_with_neither"
    misclass_only["verdict"] = misclass_only.apply(verdict, axis=1)
    print(pd.crosstab(misclass_only["verdict"], misclass_only["severity"], normalize="index").round(2))

    # Break down by the specific true->predicted pair too, not just
    # misclassified-vs-control in aggregate -- a pattern concentrated in
    # one specific pair (e.g. rust->healthy) points at a different fix
    # than one spread evenly across all four pairs.
    print("\n" + "=" * 70)
    print("Severity breakdown by specific confusion pair (misclassified only)")
    print("=" * 70)
    misclass_only["pair"] = misclass_only["true_label"] + " -> " + misclass_only["predicted_label"]
    print(pd.crosstab(misclass_only["pair"], misclass_only["severity"], normalize="index").round(2))

    out_path = f"{BLIND_AUDIT_DIR}/full_results_revealed.csv"
    df.to_csv(out_path, index=False)
    print(f"\nFull merged results saved to {out_path}")


if __name__ == "__main__":
    main()
