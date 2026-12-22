# VoxPath on a Mac (venv, no GPU)

The laptop is for **data preparation, the RQ1 probing work and debugging**. Fine-tuning the full
5-fold baseline (RQ0) needs a GPU: do that on the lab computer (see `SETUP.md`) or on a GPU service.

Everything goes in the `Final_Project` folder, with the same layout as on the lab machine:

```
~/Desktop/MASTER/AUDIO/Final_Project/     ($BASE below)
├── VoxPath/     this repo (the only copy, linked to GitHub)
│   └── venv/    the Python environment (listed in .gitignore, so it is never committed)
├── svd/         SVD audio (any sub-folder layout; prep searches it recursively)
├── cache/       svd_phrase_16k.h5, written by prep
└── hf_cache/    HuBERT weights (~380 MB)
```

Every command below uses `$BASE`. It only lasts for the terminal window it is set in, so set it in
each new terminal (if it is empty, a path like `$BASE/cache` becomes a path at the top of the disk and fails with "Permission denied"):

```bash
export BASE=$HOME/Desktop/MASTER/AUDIO/Final_Project
```

## 1. Python and git

```bash
python3 --version        # 3.10, 3.11 or 3.12 is safest for torch / parselmouth wheels
git --version            # if missing, macOS offers to install the command line tools
```

If Python is older than 3.10 or newer than 3.12, install one with Homebrew
(`brew install python@3.11`) and use `python3.11` instead of `python3` below.

## 2. Code and environment

```bash
export BASE=$HOME/Desktop/MASTER/AUDIO/Final_Project
cd $BASE
# the repo is already in $BASE/VoxPath; on a new machine get it with:
# git clone https://github.com/mifer29/VoxPath.git

cd $BASE/VoxPath
python3.11 -m venv venv                # the default python3 on macOS is 3.9, too old
source $BASE/VoxPath/venv/bin/activate
python -m pip install --upgrade pip

cd $BASE/VoxPath
pip install torch
pip install "transformers>=4.40" yacs h5py soundfile scipy scikit-learn pandas matplotlib sbvoicedb
pip install praat-parselmouth          # RQ1 voice measures (F0, jitter, shimmer, HNR)
```

(These are the same packages as `environment.sh`; the only change is that there is no conda.)

Check:
```bash
python -c "import torch, transformers, parselmouth; print(torch.__version__, transformers.__version__, parselmouth.VERSION)"
python -c "import torch; print('mps:', torch.backends.mps.is_available())"
```

Every new terminal:
```bash
export BASE=$HOME/Desktop/MASTER/AUDIO/Final_Project
source $BASE/VoxPath/venv/bin/activate
cd $BASE/VoxPath
```

## 3. Data

Put the SVD audio in `$BASE/svd`. Use the same source as on the lab computer, so both machines
hold the same files. The SVD is hosted on Zenodo (CC BY 4.0) and the `sbvoicedb` package can download
it; the whole database is large, so check your free disk space first, and if the source lets you
download only the sentence recordings, that is all this project needs.

The cohort script looks for files named `<AufnahmeID>-phrase.wav`. Check what you got:

```bash
find $BASE/svd -iname "*phrase*" | head
find $BASE/svd -iname "*phrase*" | wc -l      # should be in the thousands
```

- Names like `123-phrase.wav`: nothing to do.
- Other `.wav` names: set `PATTERN` in step 4 (e.g. `PATTERN="{session_id}_phrase.wav"`).
- Files in another format (e.g. `.nsp`): stop and ask, because they need a conversion step first.

## 4. Prepare the data

```bash
cd $BASE/VoxPath
source $BASE/VoxPath/venv/bin/activate
bash prep.sh
```

(`prep.sh` defaults to `AUDIO_ROOT=../svd` and `H5=../cache/svd_phrase_16k.h5`, which match the
layout above. Override with environment variables if yours differs.)

It runs `build_cohort`, `make_folds` and `cache_audio`. Read the output:

- **build_cohort**: sessions per class next to Walter et al.'s counts, and any session without audio.
  The NP count will probably be above 634 (see the note in the cohort walkthrough).
- **make_folds**: train / val / test counts per fold. Every class must appear in every val and test split.
- **cache_audio**: durations per class and the suggested `INPUT.MAX_SECONDS`. Copy it into
  `config/baseline.yml` and `config/debug.yml`.

### Keep the folds identical on both machines
The fold file is the reproducibility artefact. Generate it **once** and commit it:

```bash
git add splits/ && git commit -m "cohort and folds" && git push
```

On the lab computer, `git pull` and do not trust a regenerated file: library versions can differ
between machines. After running `prep.sh` there, run `git diff splits/`; if anything changed,
restore the committed version with `git checkout splits/`.

## 5. What you can run on the Mac

Smoke test of the training code on CPU (slow, only to check that nothing crashes):
```bash
export HF_HOME=$BASE/hf_cache          # keeps the downloaded HuBERT weights next to the project
python train.py --config_file config/debug.yml MODEL.DEVICE cpu
```
It must end with a `TEST fold 0 ...` line. `train.py` was written for CUDA; CPU is supported for
debugging only. Apple's GPU (`mps`) is not set up or tested in this code, so use `cpu`.

Do **not** launch `run.sh` (the 5-fold baseline) on the Mac: fine-tuning HuBERT on CPU is far too slow.

RQ1 (frozen features, logistic regression, Praat measures) does not need a GPU: extracting
features for ~1200 short clips on CPU should take minutes to tens of minutes. The probing scripts
are the next piece of code to write; they will use `pooled_hidden_states()` from
`model/hubert_classifier.py`.

## 6. Moving work between the Mac and the lab computer

- Code, configs, `splits/` and `experiments.md`: through git (edit here, `git pull` on the lab machine).
- Results and checkpoints from the lab machine (`models/<run>/`): copy them off before shutting it down
  (see section 4 of `SETUP.md`), then bring `best.pth` files here if you want to run RQ2 on the Mac.
- Never commit `venv/`, `svd/`, `cache/`, `hf_cache/` or `models/`.

## 7. Common problems

| symptom | cause / fix |
|---|---|
| `ModuleNotFoundError: prep` or `data` | run from the repo folder (`cd $BASE/VoxPath`) with `python -m prep.build_cohort ...` |
| `pip install praat-parselmouth` fails | usually a too-new Python; use 3.11 (`python3.11 -m venv ...`) |
| "No audio found at all" | wrong `AUDIO_ROOT` or `PATTERN`; check step 3 |
| `CUDA is not available` | add `MODEL.DEVICE cpu` to the command |
| HuBERT downloads again every time | `HF_HOME` not exported in this terminal |
