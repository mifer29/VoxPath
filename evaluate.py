"""Aggregate the test predictions of all folds of a run.

    python evaluate.py --run models/hubert_baseline
    python evaluate.py --run models/hubert_fusion --compare models/hubert_baseline    # paired, fold by fold

Writes in the run folder: metrics.json, summary.md, confusion.png, curves.png.
Mean +- SD are over folds (SD with ddof=1); "pooled" = all test predictions concatenated.
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.labels import CLASSES  # noqa: E402
from utils.metrics import compute_metrics  # noqa: E402

WALTER = {"accuracy": 0.72, "macro_f1": 0.63}  # Walter et al. 2026, HuBERT, 4 classes, single 80:20 split
HEADLINE = ["accuracy", "macro_f1", "uar"]


def load_run(run, n_folds):
    preds = []
    for k in range(n_folds):
        p = os.path.join(run, "fold_{}".format(k), "predictions.csv")
        if not os.path.exists(p):
            sys.exit("missing {} (fold not trained/tested yet?)".format(p))
        preds.append(pd.read_csv(p, dtype={"session_id": str, "speaker_id": str}))
    allp = pd.concat(preds, ignore_index=True)
    dup = allp.session_id[allp.session_id.duplicated()]
    if len(dup):
        sys.exit("sessions predicted in more than one fold: {}".format(dup.tolist()[:10]))
    return preds


def fold_table(preds):
    rows = []
    for k, p in enumerate(preds):
        m = compute_metrics(p["label"], p["pred"], sex=p["sex"])
        row = {"fold": k, "n": m["n"], **{h: m[h] for h in HEADLINE}}
        row.update({"recall_" + c: m["recall"][c] for c in CLASSES})
        for s, v in m.get("by_sex", {}).items():
            row["macro_f1_" + s] = v["macro_f1"]
        rows.append(row)
    return pd.DataFrame(rows)


def mean_sd(df):
    cols = [c for c in df.columns if c not in ("fold", "n")]
    return {c: (float(df[c].mean()), float(df[c].std(ddof=1)) if len(df) > 1 else 0.0) for c in cols}


def plot_confusion(cm, path, title):
    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, "{}\n{:.0%}".format(cm[i, j], norm[i, j]), ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_curves(run, n_folds, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for k in range(n_folds):
        h = os.path.join(run, "fold_{}".format(k), "history.csv")
        if not os.path.exists(h):
            continue
        h = pd.read_csv(h)
        axes[0].plot(h.epoch, h.train_loss, color="C{}".format(k), ls="--", lw=1)
        axes[0].plot(h.epoch, h.val_loss, color="C{}".format(k), lw=1, label="fold {}".format(k))
        axes[1].plot(h.epoch, h.val_macro_f1, color="C{}".format(k), lw=1)
    axes[0].set_title("loss (dashed = train, solid = val)", fontsize=9)
    axes[1].set_title("validation macro F1", fontsize=9)
    for a in axes:
        a.set_xlabel("epoch")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="LOG_ROOT/LOG_NAME folder containing fold_0 .. fold_{K-1}")
    ap.add_argument("--compare", default="", help="another run with the same folds: paired differences")
    ap.add_argument("--n_folds", type=int, default=5)
    args = ap.parse_args()

    preds = load_run(args.run, args.n_folds)
    table = fold_table(preds)
    summary = mean_sd(table)
    allp = pd.concat(preds, ignore_index=True)
    pooled = compute_metrics(allp["label"], allp["pred"], sex=allp["sex"])

    lines = ["# {}".format(args.run), "",
             "Test folds: {} recordings in total. Mean ± SD over {} folds.".format(len(allp), args.n_folds), "",
             "| metric | mean ± SD | pooled |", "|---|---|---|"]
    for c, (m, s) in summary.items():
        pv = pooled.get(c)
        if pv is None and c.startswith("recall_"):
            pv = pooled["recall"][c[7:]]
        if pv is None and c.startswith("macro_f1_"):
            pv = pooled.get("by_sex", {}).get(c[9:], {}).get("macro_f1")
        lines.append("| {} | {:.3f} ± {:.3f} | {} |".format(c, m, s, "" if pv is None else "{:.3f}".format(pv)))
    lines += ["", "Walter et al. (HuBERT, single split): accuracy {accuracy:.2f}, F1 {macro_f1:.2f}".format(**WALTER),
              "Majority class ('always NP') accuracy on this cohort: {:.3f}".format((allp.label == 0).mean()), "",
              "## Per fold", "", "```", table.round(3).to_string(index=False), "```"]

    result = {"run": args.run, "per_fold": table.to_dict(orient="records"),
              "mean_sd": summary, "pooled": pooled, "walter": WALTER}

    if args.compare:
        other = fold_table(load_run(args.compare, args.n_folds))
        lines += ["", "## Paired comparison: {} minus {}".format(args.run, args.compare), "",
                  "| metric | per-fold differences | mean ± SD |", "|---|---|---|"]
        result["paired_vs"] = {"run": args.compare}
        for k, p in enumerate(preds):
            q = pd.read_csv(os.path.join(args.compare, "fold_{}".format(k), "predictions.csv"), dtype={"session_id": str})
            if set(p.session_id) != set(q.session_id):
                sys.exit("fold {} has different test sessions in the two runs: not a paired comparison".format(k))
        for c in HEADLINE + ["recall_" + c for c in CLASSES]:
            d = table[c].values - other[c].values
            result["paired_vs"][c] = {"diffs": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1))}
            lines.append("| {} | {} | {:+.3f} ± {:.3f} |".format(c, " ".join("{:+.3f}".format(x) for x in d), d.mean(), d.std(ddof=1)))

    with open(os.path.join(args.run, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.run, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    plot_confusion(pooled["confusion"], os.path.join(args.run, "confusion.png"),
                   "{} (all folds, row-normalised)".format(os.path.basename(os.path.normpath(args.run))))
    plot_curves(args.run, args.n_folds, os.path.join(args.run, "curves.png"))
    print("\n".join(lines))
    print("\nWrote metrics.json, summary.md, confusion.png, curves.png in {}".format(args.run))


if __name__ == "__main__":
    main()
