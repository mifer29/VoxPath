"""Linear probing on the same speaker-grouped 5 folds as the fine-tuning runs (RQ1 / RQ2).

    python -m probe.probe --feats features/hubert_pretrained.npz --name hubert_pretrained   # one probe per layer
    python -m probe.probe --praat features/praat.csv --name praat                           # Praat measures
    python -m probe.probe --feats features/hubert_baseline_ft.npz --name hubert_baseline_ft # RQ2

Per fold k: standardise on fold k's train split, logistic regression (class-balanced weights,
matching the class-weighted loss of RQ0), C chosen by validation macro F1, refit on train + val,
scored on the test fold. Metrics as in evaluate.py: mean ± SD over folds and pooled.

Writes probes/<name>/: results.csv (one row per layer / feature set and fold), summary.md,
predictions.csv, and layers.png for layer-wise features.
"""
import argparse
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from config import cfg
from data.labels import CLASSES
from utils.metrics import compute_metrics

C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
HEADLINE = ["accuracy", "macro_f1", "uar"]


def fit(Xtr, ytr, C, seed):
    sc = StandardScaler().fit(Xtr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=3000, random_state=seed)
        clf.fit(sc.transform(Xtr), ytr)
    return lambda X: clf.predict(sc.transform(X))


def probe_fold(X, y, split, seed):
    """X (N, D) with NaNs allowed (filled with the train median); split: array of train/val/test"""
    tr, va, te = (split == "train"), (split == "val"), (split == "test")
    med = np.nanmedian(X[tr], axis=0)
    X = np.where(np.isnan(X), med, X)
    scores = {C: f1_score(y[va], fit(X[tr], y[tr], C, seed)(X[va]), average="macro") for C in C_GRID}
    best_C = max(C_GRID, key=lambda c: (scores[c], -c))  # ties: stronger regularisation
    trva = tr | va
    pred = fit(X[trva], y[trva], best_C, seed)(X[te])
    return pred, best_C, scores[best_C]


def flat(m):
    d = {k: m[k] for k in HEADLINE}
    d.update({"recall_" + c: m["recall"][c] for c in CLASSES})
    d.update({"macro_f1_" + s: v["macro_f1"] for s, v in m.get("by_sex", {}).items()})
    return d


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feats", help="npz from probe.extract_features (layer-wise)")
    ap.add_argument("--praat", help="csv from probe.praat_features")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out_root", default="probes")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()
    if bool(args.feats) == bool(args.praat):
        ap.error("give exactly one of --feats / --praat")

    df = pd.read_csv(cfg.DATASETS.FOLDS_FILE, dtype={"session_id": str})
    y, sex = df["label"].astype(int).values, df["sex"].values
    n_folds = sum(c.startswith("split_f") for c in df.columns)

    if args.feats:
        z = np.load(args.feats, allow_pickle=True)
        if list(z["session_id"]) != list(df.session_id):
            raise ValueError("session order of {} differs from {}".format(args.feats, cfg.DATASETS.FOLDS_FILE))
        F = z["feats"]  # (1 or n_folds, N, L, D)
        sets = {"layer_{:02d}".format(l): (lambda k, l=l: F[k if len(F) > 1 else 0][:, l, :]) for l in range(F.shape[2])}
    else:
        P = pd.read_csv(args.praat, dtype={"session_id": str}).set_index("session_id").loc[df.session_id]
        cols = [c for c in P.columns if c != "duration"]
        sets = {"praat": (lambda k: P[cols].values),
                "praat+duration": (lambda k: P.values)}

    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    rows, preds = [], []
    for name, getX in sets.items():
        pooled_pred = np.full(len(y), -1)
        for k in range(n_folds):
            split = df["split_f{}".format(k)].values
            pred, C, val_f1 = probe_fold(getX(k).astype(np.float64), y, split, args.seed)
            te = split == "test"
            pooled_pred[te] = pred
            m = compute_metrics(y[te], pred, sex[te])
            rows.append({"features": name, "fold": k, "C": C, "val_macro_f1": val_f1, **flat(m)})
        m = compute_metrics(y, pooled_pred, sex)
        rows.append({"features": name, "fold": "pooled", **flat(m)})
        preds.append(pd.DataFrame({"session_id": df.session_id, "features": name, "label": y, "pred": pooled_pred}))
        r = [x for x in rows if x["features"] == name and x["fold"] != "pooled"]
        print("{:16s} macro F1 {:.3f} ± {:.3f} | acc {:.3f} | UAR {:.3f}".format(
            name, np.mean([x["macro_f1"] for x in r]), np.std([x["macro_f1"] for x in r], ddof=1),
            np.mean([x["accuracy"] for x in r]), np.mean([x["uar"] for x in r])), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "results.csv"), index=False)
    pd.concat(preds).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    per = res[res.fold != "pooled"]
    metric_cols = [c for c in per.columns if c not in ("features", "fold", "C", "val_macro_f1")]
    mean, sd = per.groupby("features", sort=False)[metric_cols].mean(), per.groupby("features", sort=False)[metric_cols].std()
    lines = ["# probes/{}".format(args.name), "",
             "Source: {}. Logistic regression (balanced class weights), C by validation macro F1, "
             "refit on train + val; mean ± SD over {} test folds.".format(args.feats or args.praat, n_folds), "",
             "| features | " + " | ".join(metric_cols) + " |", "|---" * (len(metric_cols) + 1) + "|"]
    for f in mean.index:
        lines.append("| {} | ".format(f) + " | ".join("{:.3f} ± {:.3f}".format(mean.loc[f, c], sd.loc[f, c])
                                                        for c in metric_cols) + " |")
    best = mean["macro_f1"].idxmax()
    lines += ["", "Best by mean macro F1: **{}** ({:.3f}). Chosen C per fold and set: see results.csv.".format(
        best, mean.loc[best, "macro_f1"])]
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")

    if args.feats:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        L = np.arange(len(mean))
        fig, ax = plt.subplots(figsize=(6.5, 3.6))
        for c, lab in [("macro_f1", "macro F1"), ("uar", "UAR"), ("accuracy", "accuracy")]:
            ax.errorbar(L, mean[c].values, yerr=sd[c].values, marker="o", ms=4, capsize=2, label=lab)
        ax.set_xticks(L)
        ax.set_xlabel("HuBERT layer (0 = before the transformer)")
        ax.set_ylabel("test score (mean ± SD, 5 folds)")
        ax.set_title(args.name)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "layers.png"), dpi=150)
    print("wrote {}".format(out_dir))


if __name__ == "__main__":
    main()
