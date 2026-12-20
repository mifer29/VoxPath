# Fresh-machine setup (the GPU computer resets on shutdown)

Everything goes in one folder: `/media/DiscoLocal/MUDLAVSP/Miguel/Audio`.

```
Audio/
├── VoxPath/     this repo
├── svd/         SVD audio (any sub-folder layout; prep searches it recursively)
├── cache/       svd_phrase_16k.h5, written by prep
└── hf_cache/    HuBERT weights (~380 MB)
```

## 1. Code and environment
```bash
export BASE=/media/DiscoLocal/MUDLAVSP/Miguel/Audio
cd $BASE
git clone https://github.com/mifer29/VoxPath.git      # your repo URL

# only if "conda: command not found"
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh -b -p ~/miniconda3
source ~/miniconda3/etc/profile.d/conda.sh

conda create -n voxpath python=3.10 -y -c conda-forge --override-channels
conda activate voxpath
cd $BASE/VoxPath
bash environment.sh
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
The last line must print `True` and the GPU name.

## 2. Data (once per machine reset; the splits are in git)
Put the SVD audio in `$BASE/svd`, then:
```bash
cd $BASE/VoxPath
bash prep.sh
```
If the sentence files are not named `<AufnahmeID>-phrase.wav`, set the pattern:
`PATTERN="{session_id}_phrase.wav" bash prep.sh` (and `AUDIO_ROOT=...` if the folder differs).

Read the output:
- **build_cohort**: sessions per class next to Walter et al.'s counts, and any session without audio.
- **make_folds**: train / val / test counts per fold. Every class must appear in every val and test split.
- **cache_audio**: durations per class and the suggested `INPUT.MAX_SECONDS`. Copy it into
  `config/baseline.yml` and `config/debug.yml`.

The first time only: `git add splits/ && git commit -m "cohort and folds" && git push`.
After that the fold file is fixed; re-running `make_folds` with the same seed recreates the same file
(check with `git diff splits/`).

## 3. Debug, then train
```bash
cd /media/DiscoLocal/MUDLAVSP/Miguel/Audio/VoxPath
conda activate voxpath
export HF_HOME=/media/DiscoLocal/MUDLAVSP/Miguel/Audio/hf_cache   # keeps the downloaded weights on this disk

python train.py --config_file config/debug.yml          # ~2 min: must end with "TEST fold 0 ..."

nohup bash run.sh > run.out 2>&1 &                       # 5 folds + evaluate.py
tail -f run.out          # Ctrl+C stops watching, not the training
```
One fold only: `python train.py --config_file config/baseline.yml DATASETS.FOLD 0`.
Out of GPU memory: add `SOLVER.IMS_PER_BATCH 8 SOLVER.GRAD_ACCUM 2` (same effective batch).

Results: `models/hubert_baseline/summary.md`, `confusion.png`, `curves.png`; per fold
`models/hubert_baseline/fold_<k>/` (`train_log.txt`, `history.csv`, `predictions.csv`, `best.pth`).

## 4. BEFORE turning the computer off
Unless you have checked that this disk survives a shutdown, copy to USB / cloud:

| What | Why |
|---|---|
| `models/<run>/fold_*/predictions.csv`, `test_metrics.json`, `history.csv`, `train_log.txt`, `config.yaml` | results for the paper |
| `models/<run>/summary.md`, `metrics.json`, `*.png` | aggregated results |
| `models/<run>/fold_*/best.pth` (~380 MB each) | needed for RQ2 (probing the fine-tuned models) |
| `models/<run>/fold_*/checkpoint_last.pth` | only if a training is unfinished |

```bash
cd /media/DiscoLocal/MUDLAVSP/Miguel/Audio/VoxPath
tar -cf ../backup_$(date +%F_%H%M).tar models        # then copy it off the machine
```
Without the checkpoints (a few MB): `tar -cf ../results_$(date +%F_%H%M).tar --exclude='*.pth' models`.
Also commit and push any change to the code or configs, and the scores in `experiments.md`.

## 5. Restore a backup
After steps 1 and 2:
```bash
cd /media/DiscoLocal/MUDLAVSP/Miguel/Audio/VoxPath
tar -xf ../backup_<date>.tar
# only to continue an unfinished fold:
python train.py --config_file config/baseline.yml DATASETS.FOLD 3 SOLVER.RESUME models/hubert_baseline/fold_3/checkpoint_last.pth
# then the remaining folds and the aggregation:
FIRST=4 nohup bash run.sh > run.out 2>&1 &
```
Resume with the same config and options as the original run. `checkpoint_last.pth` is written every
5 epochs, so work after the last one is repeated.
