"""Time-averaged hidden states of every HuBERT layer for all 1181 sessions (RQ1 / RQ2 probing).

    # RQ1: frozen pretrained HuBERT (one feature set, used for every fold)
    python -m probe.extract_features --out features/hubert_pretrained.npz

    # RQ2: the fine-tuned models of a run (fold k's model for fold k)
    python -m probe.extract_features --run models/hubert_baseline --out features/hubert_baseline_ft.npz

Output npz: feats float32 (F, N, L, D) with F = 1 (pretrained) or 5 (one per fold), L = 13 states
(0 = before the transformer, 12 = last layer); session_id (N,) in the order of the folds file.

Each clip goes through the model on its own (batch 1, no padding), cropped to INPUT.MAX_SECONDS
from the start, as in validation / test. Model in eval mode: no dropout, LayerDrop or time masking.
"""
import argparse
import os
import time

import h5py
import numpy as np
import pandas as pd
import torch
from yacs.config import CfgNode as CN

from config import cfg
from model import make_model


def load_model(run_dir, fold, device):
    c = cfg.clone()
    c.defrost()
    if run_dir:
        with open(os.path.join(run_dir, "fold_{}".format(fold), "config.yaml")) as fh:
            saved = CN.load_cfg(fh)
        saved.MODEL.pop("DEVICE_ID")  # yacs literal_evals '0' into the int 0 on merge -> type error; unused here
        c.merge_from_other_cfg(saved)
    c.MODEL.DEVICE = device
    c.freeze()
    model = make_model(c)
    if run_dir:
        state = torch.load(os.path.join(run_dir, "fold_{}".format(fold), "best.pth"), map_location="cpu",
                           weights_only=False)
        model.load_state_dict(state["state_dict"])
    return model.to(device).eval(), c


@torch.no_grad()
def extract(model, wavs, max_len, device, tag):
    out, t0 = [], time.time()
    for i, x in enumerate(wavs):
        x = x[:max_len]
        wav = torch.from_numpy(x).float()[None].to(device)
        f = model.pooled_hidden_states(wav, torch.tensor([len(x)], device=device))
        out.append(f[0].cpu().numpy())
        if (i + 1) % 200 == 0:
            print("  {} {}/{} ({:.0f} s)".format(tag, i + 1, len(wavs), time.time() - t0), flush=True)
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="", help="run folder with fold_k/best.pth (RQ2); empty = pretrained")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                    ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--folds", default="0,1,2,3,4", help="folds to extract with --run")
    args = ap.parse_args()

    df = pd.read_csv(cfg.DATASETS.FOLDS_FILE, dtype={"session_id": str})
    with h5py.File(cfg.DATASETS.H5, "r") as h5:
        wavs = [h5[s][()].astype(np.float32) for s in df.session_id]
    max_len = int(round(cfg.INPUT.MAX_SECONDS * cfg.INPUT.SAMPLE_RATE))
    print("{} sessions, device {}".format(len(wavs), args.device))

    folds = [int(k) for k in args.folds.split(",")] if args.run else [None]
    feats = []
    for k in folds:
        model, c = load_model(args.run, k, args.device)
        if c.INPUT.NORMALIZE:
            raise NotImplementedError("INPUT.NORMALIZE True is not handled here")
        feats.append(extract(model, wavs, max_len, args.device, "fold {}".format(k) if args.run else "pretrained"))
        del model
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, feats=np.stack(feats).astype(np.float32), session_id=df.session_id.values,
             folds=np.array(folds if args.run else [-1]), source=args.run or cfg.MODEL.PRETRAINED)
    print("wrote {} {}".format(args.out, np.stack(feats).shape))


if __name__ == "__main__":
    main()
