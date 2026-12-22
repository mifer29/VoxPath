"""Classic Praat voice measures for every session (RQ1 reference features).

    python -m probe.praat_features --out features/praat.csv

Computed with parselmouth on the cached 16 kHz sentence recordings (whole clip, not cropped):
F0 mean / SD / range (semitones), jitter (local, RAP, PPQ5), shimmer (local, APQ3, APQ5, APQ11),
mean HNR, CPPS, duration. Standard Praat voice-report settings, pitch range 75-600 Hz.

Note: these are measured on connected speech (a sentence), not a sustained vowel, so jitter and
shimmer include prosodic variation and are less reliable than on /a/; report that.
NaN where Praat finds no voicing; the probe fills them with the training median.
"""
import argparse
import os

import h5py
import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

from config import cfg

F0_MIN, F0_MAX = 75, 600


def measures(x, sr):
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    out = {"duration": snd.duration}
    pitch = snd.to_pitch_cc(time_step=0.01, pitch_floor=F0_MIN, pitch_ceiling=F0_MAX)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    out["voiced_frac"] = len(f0) / max(pitch.get_number_of_frames(), 1)
    if len(f0) >= 3:
        st = 12 * np.log2(f0 / 100.0)
        out.update(f0_mean=float(np.mean(f0)), f0_sd_st=float(np.std(st)),
                   f0_range_st=float(np.percentile(st, 95) - np.percentile(st, 5)))
    pp = call(snd, "To PointProcess (periodic, cc)", F0_MIN, F0_MAX)
    j = (0, 0, 0.0001, 0.02, 1.3)
    out["jitter_local"] = call(pp, "Get jitter (local)", *j)
    out["jitter_rap"] = call(pp, "Get jitter (rap)", *j)
    out["jitter_ppq5"] = call(pp, "Get jitter (ppq5)", *j)
    s = (0, 0, 0.0001, 0.02, 1.3, 1.6)
    out["shimmer_local"] = call([snd, pp], "Get shimmer (local)", *s)
    out["shimmer_apq3"] = call([snd, pp], "Get shimmer (apq3)", *s)
    out["shimmer_apq5"] = call([snd, pp], "Get shimmer (apq5)", *s)
    out["shimmer_apq11"] = call([snd, pp], "Get shimmer (apq11)", *s)
    hnr = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=F0_MIN, silence_threshold=0.1, periods_per_window=1.0)
    out["hnr_mean"] = call(hnr, "Get mean", 0, 0)
    try:
        pcg = call(snd, "To PowerCepstrogram", 60, 0.002, 5000, 50)
        out["cpps"] = call(pcg, "Get CPPS", "yes", 0.02, 0.0005, 60, 330, 0.05, "Parabolic", 0.001, 0.05,
                           "Exponential decay", "Robust")
    except parselmouth.PraatError:
        out["cpps"] = np.nan
    return {k: (np.nan if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v))
            for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="features/praat.csv")
    args = ap.parse_args()
    df = pd.read_csv(cfg.DATASETS.FOLDS_FILE, dtype={"session_id": str})
    rows = []
    with h5py.File(cfg.DATASETS.H5, "r") as h5:
        sr = int(h5.attrs["sr"])
        for i, sid in enumerate(df.session_id):
            rows.append({"session_id": sid, **measures(h5[sid][()], sr)})
            if (i + 1) % 200 == 0:
                print("  {}/{}".format(i + 1, len(df)), flush=True)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_csv(args.out, index=False)
    print("wrote {} {}; NaN per column:".format(args.out, out.shape))
    print(out.isna().sum()[out.isna().sum() > 0].to_string() or "  none")


if __name__ == "__main__":
    main()
