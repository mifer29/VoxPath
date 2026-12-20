"""Speaker-independent stratified K-fold split, with a validation split inside every training fold.

    python -m prep.make_folds --cohort splits/cohort.csv --seed 1234

Output (one row per session): the cohort columns + `test_fold` + `split_f0 .. split_f{K-1}`,
where split_fk is 'train', 'val' or 'test' for fold k. All sessions of a speaker always share
the same split, which the script asserts before writing.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from data.labels import CLASSES


def check_disjoint(df, col):
    spk = {s: set(df.loc[df[col] == s, "speaker_id"]) for s in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        both = spk[a] & spk[b]
        assert not both, "{}: speakers in both {} and {}: {}".format(col, a, b, sorted(both)[:10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="splits/cohort.csv")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--val_frac", type=float, default=0.15, help="approx. fraction of each training fold used for validation")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(args.cohort), "folds_seed{}.csv".format(args.seed))

    df = pd.read_csv(args.cohort, dtype={"session_id": str, "speaker_id": str})
    y = df["label"].values
    groups = df["speaker_id"].values
    n = len(df)

    test_fold = np.full(n, -1)
    outer = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    for k, (_, te) in enumerate(outer.split(np.zeros(n), y, groups)):
        test_fold[te] = k
    assert (test_fold >= 0).all(), "some sessions were never assigned to a test fold"
    df["test_fold"] = test_fold

    n_inner = max(2, int(round(1.0 / args.val_frac)))
    for k in range(args.n_folds):
        col = "split_f{}".format(k)
        split = np.where(test_fold == k, "test", "train").astype(object)
        tr = np.where(test_fold != k)[0]
        inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=args.seed + k)
        _, va = next(inner.split(np.zeros(len(tr)), y[tr], groups[tr]))
        split[tr[va]] = "val"
        df[col] = split
        check_disjoint(df, col)

    # every session is in exactly one test fold; speakers never cross test folds
    assert df.groupby("speaker_id")["test_fold"].nunique().max() == 1

    print("Sessions per class and split (train / val / test):")
    rows = []
    for k in range(args.n_folds):
        col = "split_f{}".format(k)
        ct = pd.crosstab(df[col], df["class"]).reindex(index=["train", "val", "test"], columns=CLASSES).fillna(0).astype(int)
        rows.append(pd.Series({c: "{:3d} / {:3d} / {:3d}".format(*ct[c].tolist()) for c in CLASSES}, name="fold {}".format(k)))
        if (ct.loc[["val", "test"]] == 0).any().any():
            print("WARNING: fold {} has a class with no validation or test sessions".format(k))
    print(pd.DataFrame(rows).to_string())

    df.to_csv(out, index=False)
    print("\nWrote {}".format(out))


if __name__ == "__main__":
    sys.exit(main())
