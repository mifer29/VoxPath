import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def read_folds(cfg):
    df = pd.read_csv(cfg.DATASETS.FOLDS_FILE, dtype={"session_id": str, "speaker_id": str})
    col = "split_f{}".format(cfg.DATASETS.FOLD)
    if col not in df.columns:
        raise ValueError("{} has no column {} (DATASETS.FOLD out of range?)".format(cfg.DATASETS.FOLDS_FILE, col))
    return df, col


class SVDDataset(Dataset):
    """Sentence recordings of one split ('train' / 'val' / 'test') of one fold.

    Every item is cropped / zero-padded to INPUT.MAX_SECONDS, so default collation works.
    `length` is the number of real (non-padded) samples, used for masked pooling.
    """

    def __init__(self, cfg, split):
        df, col = read_folds(cfg)
        df = df[df[col] == split]
        if split == "train" and cfg.DATASETS.SEX:
            df = df[df["sex"] == cfg.DATASETS.SEX]
        self.meta = df.reset_index(drop=True)
        self.split = split
        self.max_len = int(round(cfg.INPUT.MAX_SECONDS * cfg.INPUT.SAMPLE_RATE))
        self.random_crop = cfg.INPUT.RANDOM_CROP and split == "train"
        self.normalize = cfg.INPUT.NORMALIZE
        with h5py.File(cfg.DATASETS.H5, "r") as h5:
            sr = int(h5.attrs["sr"])
            if sr != cfg.INPUT.SAMPLE_RATE:
                raise ValueError("{} is at {} Hz, config expects {}".format(cfg.DATASETS.H5, sr, cfg.INPUT.SAMPLE_RATE))
            missing = [s for s in self.meta.session_id if s not in h5]
            if missing:
                raise KeyError("{} sessions missing from {}, e.g. {}".format(len(missing), cfg.DATASETS.H5, missing[:5]))
            self.wavs = [h5[s][()].astype(np.float32) for s in self.meta.session_id]
        self.labels = self.meta["label"].astype(int).values
        self.n_cropped = sum(len(w) > self.max_len for w in self.wavs)

    def __len__(self):
        return len(self.wavs)

    def __getitem__(self, i):
        x = self.wavs[i]
        if len(x) > self.max_len:
            start = np.random.randint(0, len(x) - self.max_len + 1) if self.random_crop else 0
            x = x[start:start + self.max_len]
        n = len(x)
        if self.normalize:
            x = (x - x.mean()) / (x.std() + 1e-7)
        out = np.zeros(self.max_len, dtype=np.float32)
        out[:n] = x
        return {"wav": torch.from_numpy(out), "length": n, "label": int(self.labels[i]), "index": i}
