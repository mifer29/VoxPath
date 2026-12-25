"""Confound analysis: how much of the pathology signal could come from sex, age and speaking duration?

    python -m probe.confounds                       # all three parts, writes probes/confounds/

Three parts, all on the same speaker-grouped 5 folds as every other result:

A. What the HuBERT layers encode about the confounds (pretrained features, and fine-tuned if present):
   sex (logistic regression, balanced accuracy), age and duration (ridge regression, R2).
B. Shortcut baseline: classify the 4 classes from the confounds alone (sex / age / duration and all
   three together), and layer 4 with and without the confounds appended. If confounds alone come
   close to the HuBERT probe, the model's real contribution is only the margin above them.
C. Stratified evaluation of the trained runs and the layer-4 probe from their saved test predictions:
   macro F1 and per-class recall within each sex and on the age-matched subset (age >= AGE_MIN,
   where the class mean ages are 52 to 61 y instead of 28 to 58 y).
"""
import argparse
import glob
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, r2_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import cfg
from data.labels import CLASSES
from probe.probe import probe_fold

AGE_MIN = 40
ALPHAS = [1e-1, 1, 10, 100, 1e3, 1e4]


def load_meta():
    df = pd.read_csv(cfg.DATASETS.FOLDS_FILE, dtype={"session_id": str})
    dur = pd.read_csv("splits/durations.csv", dtype={"session_id": str})[["session_id", "duration_s"]]
    df = df.merge(dur, on="session_id", how="left")
    if df.duration_s.isna().any():
        raise ValueError("sessions without a duration in splits/durations.csv")
    df["is_male"] = (df.sex == "M").astype(float)
    return df


def ridge_fold(X, y, split):
    """ridge regression, alpha by validation R2, refit on train + val -> test predictions"""
    tr, va, te = split == "train", split == "val", split == "test"
    fit = lambda a, m: make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(X[m], y[m])
    best = max(ALPHAS, key=lambda a: r2_score(y[va], fit(a, tr).predict(X[va])))
    return fit(best, tr | va).predict(X[te])


def sex_fold(X, y, split):
    tr, va, te = split == "train", split == "val", split == "test"
    def fit(c, m):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced",
                                                                      max_iter=3000)).fit(X[m], y[m])
    grid = [1e-4, 1e-3, 1e-2, 1e-1, 1]
    best = max(grid, key=lambda c: balanced_accuracy_score(y[va], fit(c, tr).predict(X[va])))
    return fit(best, tr | va).predict(X[te])


def part_a(df, feats, out_dir):
    """per layer: sex balanced accuracy, age R2 / MAE, duration R2 (mean ± SD over folds)"""
    rows = []
    for name, path in feats.items():
        F = np.load(path, allow_pickle=True)["feats"]
        for l in range(F.shape[2]):
            for k in range(5):
                X = F[k if len(F) > 1 else 0][:, l, :].astype(np.float64)
                split = df["split_f{}".format(k)].values
                te = split == "test"
                age_p = ridge_fold(X, df.age.values, split)
                rows.append({"features": name, "layer": l, "fold": k,
                             "sex_bal_acc": balanced_accuracy_score(df.sex.values[te], sex_fold(X, df.sex.values, split)),
                             "age_r2": r2_score(df.age.values[te], age_p),
                             "age_mae": mean_absolute_error(df.age.values[te], age_p),
                             "dur_r2": r2_score(df.duration_s.values[te], ridge_fold(X, df.duration_s.values, split))})
            r = [x for x in rows if x["features"] == name and x["layer"] == l]
            print("  A {:22s} layer {:2d}: sex {:.3f} | age R2 {:.3f} (MAE {:.1f} y) | duration R2 {:.3f}".format(
                name, l, *[np.mean([x[c] for x in r]) for c in ("sex_bal_acc", "age_r2", "age_mae", "dur_r2")]), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "A_confounds_per_layer.csv"), index=False)
    return res.groupby(["features", "layer"])[["sex_bal_acc", "age_r2", "age_mae", "dur_r2"]].agg(["mean", "std"])


def part_b(df, layer4):
    """4-class probe from confounds only, and layer 4 with / without them"""
    y, rows = df.label.astype(int).values, []
    conf = {"sex": ["is_male"], "age": ["age"], "duration": ["duration_s"],
            "sex + age + duration": ["is_male", "age", "duration_s"]}
    sets = {n: (lambda k, c=c: df[c].values) for n, c in conf.items()}
    if layer4 is not None:
        sets["layer 4"] = lambda k: layer4
        sets["layer 4 + sex + age + duration"] = lambda k: np.hstack([layer4, df[conf["sex + age + duration"]].values])
    for name, getX in sets.items():
        for k in range(5):
            split = df["split_f{}".format(k)].values
            pred, _, _ = probe_fold(getX(k).astype(np.float64), y, split, seed=1234)
            te = split == "test"
            rows.append({"features": name, "fold": k, "macro_f1": f1_score(y[te], pred, average="macro"),
                         "uar": recall_score(y[te], pred, average="macro"),
                         **{"recall_" + c: r for c, r in zip(CLASSES, recall_score(y[te], pred, labels=range(4), average=None))}})
        r = [x for x in rows if x["features"] == name]
        print("  B {:32s} macro F1 {:.3f} ± {:.3f}".format(name, np.mean([x["macro_f1"] for x in r]),
                                                       np.std([x["macro_f1"] for x in r], ddof=1)), flush=True)
    return pd.DataFrame(rows)


def subset_scores(p, mask):
    y, yp = p.label.values[mask], p.pred.values[mask]
    rec = recall_score(y, yp, labels=range(4), average=None, zero_division=0)
    return {"n": int(mask.sum()), "macro_f1": f1_score(y, yp, labels=range(4), average="macro", zero_division=0),
            **{"recall_" + c: r for c, r in zip(CLASSES, rec)}}


def part_c(df):
    """stratified scores of every run's pooled test predictions"""
    preds = {}
    for run in sorted(glob.glob("models/*/fold_4/predictions.csv")):
        run = run.split(os.sep)[1]
        preds[run] = pd.concat([pd.read_csv("models/{}/fold_{}/predictions.csv".format(run, k),
                                            dtype={"session_id": str}) for k in range(5)])[["session_id", "label", "pred"]]
    for name in ("hubert_pretrained", "hubert_baseline_ft"):
        path = "probes/{}/predictions.csv".format(name)
        if os.path.exists(path):
            p = pd.read_csv(path, dtype={"session_id": str})
            best = "layer_04" if name == "hubert_pretrained" else "layer_07"
            preds["probe {} {}".format(name, best)] = p[p.features == best][["session_id", "label", "pred"]]
    rows = []
    for run, p in preds.items():
        p = p.merge(df[["session_id", "sex", "age"]], on="session_id")
        for sub, mask in [("all", np.ones(len(p), bool)), ("female", p.sex.values == "F"), ("male", p.sex.values == "M"),
                          ("age >= {}".format(AGE_MIN), p.age.values >= AGE_MIN)]:
            rows.append({"run": run, "subset": sub, **subset_scores(p, mask)})
    return pd.DataFrame(rows)


def fmt_table(df, cols):
    lines = ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join("{:.3f}".format(r[c]) if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="probes/confounds")
    ap.add_argument("--skip_a", action="store_true", help="skip the per-layer confound probes (the slow part)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    df = load_meta()

    feats = {n: "features/{}.npz".format(n) for n in ("hubert_pretrained", "hubert_baseline_ft")
             if os.path.exists("features/{}.npz".format(n))}
    layer4 = None
    if "hubert_pretrained" in feats:
        z = np.load(feats["hubert_pretrained"], allow_pickle=True)
        if list(z["session_id"]) != list(df.session_id):
            raise ValueError("session order of the features differs from the folds file")
        layer4 = z["feats"][0][:, 4, :]

    lines = ["# Confound analysis", "", "Same 5 speaker-grouped folds; mean ± SD over test folds.", ""]
    if not args.skip_a and feats:
        print("A. confounds encoded per layer")
        a = part_a(df, feats, args.out)
        lines += ["## A. What the layers encode (sex: balanced accuracy, chance 0.5; age / duration: R2)", "",
                  "| features | layer | sex bal. acc. | age R2 | age MAE (y) | duration R2 |", "|---|---|---|---|---|---|"]
        for (f, l), r in a.iterrows():
            lines.append("| {} | {} | {:.3f} ± {:.3f} | {:.3f} ± {:.3f} | {:.1f} | {:.3f} ± {:.3f} |".format(
                f, l, r[("sex_bal_acc", "mean")], r[("sex_bal_acc", "std")], r[("age_r2", "mean")],
                r[("age_r2", "std")], r[("age_mae", "mean")], r[("dur_r2", "mean")], r[("dur_r2", "std")]))
        lines.append("")

    print("B. shortcut baseline")
    b = part_b(df, layer4)
    b.to_csv(os.path.join(args.out, "B_shortcut_baseline.csv"), index=False)
    bm = b.groupby("features", sort=False).agg(["mean", "std"])
    lines += ["## B. 4-class probe from the confounds alone", "",
              "| features | macro F1 | UAR | recall NP | HD | LA | RP |", "|---|---|---|---|---|---|---|"]
    for f, r in bm.iterrows():
        lines.append("| {} | {:.3f} ± {:.3f} | {:.3f} | {:.2f} | {:.2f} | {:.2f} | {:.2f} |".format(
            f, r[("macro_f1", "mean")], r[("macro_f1", "std")], r[("uar", "mean")],
            *[r[("recall_" + c, "mean")] for c in CLASSES]))
    lines.append("")

    print("C. stratified evaluation")
    c = part_c(df)
    c.to_csv(os.path.join(args.out, "C_stratified.csv"), index=False)
    lines += ["## C. Stratified scores of the pooled test predictions", "",
              "Age-matched subset: age >= {} (class mean ages 52 to 61 y).".format(AGE_MIN), ""]
    lines += fmt_table(c, ["run", "subset", "n", "macro_f1"] + ["recall_" + k for k in CLASSES])
    with open(os.path.join(args.out, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(c.pivot(index="run", columns="subset", values="macro_f1").round(3).to_string())
    print("wrote {}/summary.md".format(args.out))


if __name__ == "__main__":
    main()
