"""Download the SVD sets this project needs from Zenodo and keep only the sentence recordings, as WAV.

    python -m prep.download_svd --out ../svd

For each set (healthy, Hyperfunktionelle Dysphonie, Laryngitis, Rekurrensparese) it downloads the
zip from Zenodo record 16874898 to `<out>/.<set>.zip.part`, writes every `<id>-phrase.nsp` in it as
`<out>/<set>/<id>-phrase.wav` (original 50 kHz, 16-bit) and deletes the zip. The vowels and EGG
files are skipped, so the result is small.

Interruptions (sleep, lost connection, Ctrl+C) are safe: run the same command again. A broken
download resumes where it stopped (and retries on its own a few times), and a set counts as
finished only once its `.done` marker file exists.

It also converts any `*-phrase.nsp` already under <out> (e.g. a manually downloaded set) to WAV
next to it.
"""

import argparse
import os
import tempfile
import time
import unicodedata
import zipfile
from pathlib import Path

import nspfile
import numpy as np
import requests
import soundfile as sf
from tqdm import tqdm

ZENODO = "https://zenodo.org/api/records/16874898"
SETS = ["healthy", "Hyperfunktionelle Dysphonie", "Laryngitis", "Rekurrensparese"]


def nsp_to_wav(src, dst):
    fs, x = nspfile.read(str(src))[:2]
    x = np.asarray(x).reshape(len(x), -1)[:, 0]  # acoustic channel only
    sf.write(str(dst), x, fs, subtype="PCM_16")


def download(url, size, zpath, tries=20):
    """Download to zpath, resuming a partial file with HTTP Range requests."""
    for attempt in range(1, tries + 1):
        have = zpath.stat().st_size if zpath.exists() else 0
        if have >= size:
            return
        try:
            headers = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, stream=True, timeout=60, headers=headers) as r:
                r.raise_for_status()
                if have and r.status_code != 206:  # server ignored Range: start over
                    have = 0
                with open(zpath, "ab" if have else "wb") as fo, \
                        tqdm(total=size, initial=have, unit="B", unit_scale=True) as bar:
                    for chunk in r.iter_content(1 << 20):
                        fo.write(chunk)
                        bar.update(len(chunk))
        except (requests.RequestException, OSError) as e:
            print(f"  connection problem ({e.__class__.__name__}), retry {attempt}/{tries} in 10 s")
            time.sleep(10)
    if zpath.stat().st_size < size:
        raise SystemExit("download did not complete; run the same command again to resume")


def fetch_set(name, files, out):
    dst = out / name
    done = dst / ".done"
    if done.exists():
        print(f"{name}: already finished, skipping")
        return
    f = files[unicodedata.normalize("NFC", name + ".zip")]
    zpath = out / f".{name}.zip.part"
    print(f"{name}: downloading {f['size'] / 1e9:.2f} GB")
    dst.mkdir(parents=True, exist_ok=True)
    download(f["links"]["self"], f["size"], zpath)
    with zipfile.ZipFile(zpath) as z:
        members = [m for m in z.namelist() if m.endswith("-phrase.nsp")]
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            for m in tqdm(members, desc=f"{name}: converting"):
                wav = dst / (Path(m).stem + ".wav")
                if wav.exists():
                    continue
                nsp = Path(tmp) / Path(m).name
                with z.open(m) as fi, open(nsp, "wb") as fo:
                    fo.write(fi.read())
                nsp_to_wav(nsp, wav)
                nsp.unlink()
    done.write_text(f"{len(members)}\n")
    zpath.unlink()
    print(f"{name}: {len(members)} phrase recordings in {dst}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="../svd", help="destination folder (default ../svd)")
    ap.add_argument("--sets", nargs="+", default=SETS, help="which sets to get (default: all four)")
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    # convert phrase NSP files that are already on disk
    local = [p for p in out.rglob("*-phrase.nsp") if not p.with_suffix(".wav").exists()]
    for p in tqdm(local, desc="converting local NSP"):
        nsp_to_wav(p, p.with_suffix(".wav"))

    # a set that was on disk already (all its phrase NSP now converted) counts as finished
    for d in out.iterdir():
        if d.is_dir() and any(d.rglob("*-phrase.nsp")) and not (d / ".done").exists():
            (d / ".done").write_text("local\n")

    repo = requests.get(ZENODO, timeout=60).json()
    files = {unicodedata.normalize("NFC", f["key"]): f for f in repo["files"]}
    for name in args.sets:
        fetch_set(name, files, out)

    print("\nphrase WAV files per folder:")
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        print(f"  {d.name}: {sum(1 for _ in d.rglob('*-phrase.wav'))}")


if __name__ == "__main__":
    main()
