"""Resample every cohort recording to 16 kHz mono float32 and store it in one HDF5 file.

    python -m prep.cache_audio --cohort splits/cohort.csv --audio_root ../svd --out ../cache/svd_phrase_16k.h5

HDF5 layout: one dataset per session, named by its session_id, attrs['orig_sr'].
Also writes <cohort dir>/durations.csv and prints the duration distribution per class,
which is what INPUT.MAX_SECONDS in the config should be set from.
"""
import argparse
import math
import os
from math import gcd

import h5py
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly

from data.labels import CLASSES


def load_resampled(path, target_sr):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        g = gcd(int(sr), int(target_sr))
        x = resample_poly(x, target_sr // g, int(sr) // g).astype(np.float32)
    return x, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", default="splits/cohort.csv")
    ap.add_argument("--audio_root", required=True)
    ap.add_argument("--out", required=True, help="output .h5 file")
    ap.add_argument("--sr", type=int, default=16000)
    args = ap.parse_args()

    df = pd.read_csv(args.cohort, dtype={"session_id": str, "speaker_id": str})
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    durations = []
    with h5py.File(args.out, "w") as h5:
        h5.attrs["sr"] = args.sr
        for i, r in enumerate(df.itertuples()):
            x, orig_sr = load_resampled(os.path.join(args.audio_root, r.audio), args.sr)
            d = h5.create_dataset(r.session_id, data=x)
            d.attrs["orig_sr"] = orig_sr
            durations.append({"session_id": r.session_id, "duration_s": len(x) / args.sr, "orig_sr": orig_sr,
                              "peak": float(np.abs(x).max()) if len(x) else 0.0})
            if (i + 1) % 200 == 0:
                print("  {}/{}".format(i + 1, len(df)))
    dur = pd.DataFrame(durations)
    dur_path = os.path.join(os.path.dirname(args.cohort) or ".", "durations.csv")
    dur.to_csv(dur_path, index=False)
    print("Wrote {} ({} recordings) and {}".format(args.out, len(dur), dur_path))
    print("Original sample rates: {}".format(dur["orig_sr"].value_counts().to_dict()))

    m = df.merge(dur, on="session_id")
    q = [0.0, 0.05, 0.5, 0.95, 0.99, 1.0]
    stats = m.groupby("class")["duration_s"].describe(percentiles=q[1:-1]).reindex(CLASSES)
    stats.loc["All"] = m["duration_s"].describe(percentiles=q[1:-1])
    print("\nDuration (s) per class -- also a possible confound, report it:")
    print(stats.round(2).to_string())
    short = m[m.duration_s < 1.0]
    if len(short):
        print("\nWARNING: {} recordings shorter than 1 s: {}".format(len(short), short.session_id.tolist()[:20]))
    silent = m[m.peak < 1e-3]
    if len(silent):
        print("WARNING: {} recordings look silent (peak < 1e-3): {}".format(len(silent), silent.session_id.tolist()[:20]))
    p99 = m["duration_s"].quantile(0.99)
    print("\nSuggested INPUT.MAX_SECONDS: {:.1f}  (99th percentile {:.2f} s rounded up to 0.5 s; "
          "{:.1%} of clips would be cropped)".format(math.ceil(p99 * 2) / 2, p99,
                                                     (m.duration_s > math.ceil(p99 * 2) / 2).mean()))


if __name__ == "__main__":
    main()
