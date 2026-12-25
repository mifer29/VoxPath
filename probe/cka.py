"""RQ2: how much did fine-tuning change each layer? Linear CKA between pretrained and fine-tuned features.

    python -m probe.cka --pre features/hubert_pretrained.npz --ft features/hubert_baseline_ft.npz \
                        --name hubert_baseline_ft

Linear CKA (Kornblith et al., 2019) compares two representations of the same recordings:
1 = identical up to rotation / isotropic scaling, 0 = unrelated. It needs no labels.
Computed per fold on that fold's test sessions (never seen by fold k's model), then mean ± SD.

Writes probes/<name>/cka.csv and cka.png (CKA per layer + the two probe curves, if present).
"""
import argparse
import os

import numpy as np
import pandas as pd

from config import cfg


def linear_cka(X, Y):
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    hsic = np.linalg.norm(X.T @ Y, "fro") ** 2
    return hsic / (np.linalg.norm(X.T @ X, "fro") * np.linalg.norm(Y.T @ Y, "fro"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pre", required=True)
    ap.add_argument("--ft", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out_root", default="probes")
    args = ap.parse_args()

    df = pd.read_csv(cfg.DATASETS.FOLDS_FILE, dtype={"session_id": str})
    pre, ft = np.load(args.pre, allow_pickle=True), np.load(args.ft, allow_pickle=True)
    for z in (pre, ft):
        if list(z["session_id"]) != list(df.session_id):
            raise ValueError("session order differs from {}".format(cfg.DATASETS.FOLDS_FILE))
    P, F = pre["feats"][0].astype(np.float64), ft["feats"].astype(np.float64)  # (N, L, D), (K, N, L, D)

    rows = []
    for k in range(len(F)):
        te = (df["split_f{}".format(k)] == "test").values
        for l in range(P.shape[1]):
            rows.append({"fold": k, "layer": l, "cka": linear_cka(P[te, l], F[k][te, l])})
    res = pd.DataFrame(rows)
    out_dir = os.path.join(args.out_root, args.name)
    os.makedirs(out_dir, exist_ok=True)
    res.to_csv(os.path.join(out_dir, "cka.csv"), index=False)
    s = res.groupby("layer").cka.agg(["mean", "std"])
    print(s.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].errorbar(s.index, s["mean"], yerr=s["std"], marker="o", ms=4, capsize=2, color="k")
    ax[0].set_ylim(0, 1.02)
    ax[0].set_title("CKA(pretrained, fine-tuned) per layer")
    curves = {"pretrained (frozen)": os.path.join(args.out_root, "hubert_pretrained", "results.csv"),
              "fine-tuned": os.path.join(out_dir, "results.csv")}
    for lab, path in curves.items():
        if os.path.exists(path):
            r = pd.read_csv(path)
            r = r[r.fold != "pooled"].groupby("features", sort=False).macro_f1.agg(["mean", "std"])
            ax[1].errorbar(range(len(r)), r["mean"], yerr=r["std"], marker="o", ms=4, capsize=2, label=lab)
    ax[1].set_title("linear probe, test macro F1 (mean ± SD, 5 folds)")
    ax[1].legend()
    for a in ax:
        a.set_xlabel("layer (0 = before the transformer)")
        a.set_xticks(range(P.shape[1]))
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cka.png"), dpi=150)
    print("wrote {}/cka.csv, cka.png".format(out_dir))


if __name__ == "__main__":
    main()
