# VoxPath — HuBERT 4-class voice pathology classification on SVD

Fine-tuned HuBERT base (`facebook/hubert-base-ls960`) on the sentence recordings of the Saarbrücken
Voice Database: nonpathological (NP), hyperfunctional dysphonia (HD), laryngitis (LA) and recurrent
laryngeal nerve paresis (RP), as in Walter et al. (JMIR 2026). Speaker-independent stratified 5-fold
cross-validation with a speaker-disjoint validation split inside each training fold.

Machine setup and the full sequence of commands: **[SETUP.md](SETUP.md)**.

## Pipeline
```
summary.csv (sbvoicedb) + SVD audio
  └─ prep/build_cohort.py  -> splits/cohort.csv           labels, sex, age, audio path
  └─ prep/make_folds.py    -> splits/folds_seed1234.csv   test_fold + split_f0..f4 (train/val/test)
  └─ prep/cache_audio.py   -> ../cache/svd_phrase_16k.h5  16 kHz mono, + splits/durations.csv
train.py  (one fold)       -> models/<run>/fold_k/        best.pth, history.csv, predictions.csv
evaluate.py (all folds)    -> models/<run>/               summary.md, metrics.json, confusion.png
```

## Model
Waveform cropped / zero-padded to `INPUT.MAX_SECONDS` → HuBERT (CNN encoder frozen, no attention mask,
as hubert-base was pre-trained) → one hidden state (`MODEL.LAYER`, default last) or a learned softmax
weighted sum of all 13 (`MODEL.LAYER_FUSION True`) → mean over the real (non-padded) frames → dropout →
linear → 4 logits. Class-weighted cross-entropy, AdamW (head LR ×10, fusion logits ×100), warm-up +
cosine, FP16 AMP, early stopping on validation macro F1 (ties: lower validation loss).

Hidden states are computed by an explicit pass through the encoder (`_encode`), not with
`output_hidden_states=True`: recent transformers versions drop the states of layers skipped by
LayerDrop, which would shift the layer indices during training. The result is identical to the
library's output in eval mode.

## Code
| path | content |
|---|---|
| `config/defaults.py` | every option, with comments; `baseline.yml` (RQ0), `debug.yml` |
| `data/labels.py` | class order and the `Pathologien` labels |
| `data/svd_dataset.py`, `data/build.py` | dataset of one split of one fold, loaders, class weights |
| `model/hubert_classifier.py` | the model; `pooled_hidden_states()` returns (B, 13, 768) for layer probing |
| `solver/make_optimizer.py` | AdamW parameter groups, warm-up + cosine schedule |
| `processor/trainer.py` | training loop, validation, checkpoints, early stopping, test predictions |
| `utils/metrics.py` | accuracy, macro F1, UAR, per-class recall, confusion matrix, per-sex metrics |
| `train.py`, `test.py`, `evaluate.py` | entry points |
| `run.sh`, `prep.sh` | full baseline run, data preparation |

## Useful variations (no code changes)
```bash
RUN=hubert_fusion   bash run.sh MODEL.LAYER_FUSION True          # RQ3 learned weighted sum
RUN=hubert_layer8   bash run.sh MODEL.LAYER 8                     # RQ3 intermediate layer
RUN=hubert_probe    bash run.sh MODEL.FREEZE_BACKBONE True SOLVER.BASE_LR 0.0001   # frozen backbone
python evaluate.py --run models/hubert_fusion --compare models/hubert_baseline     # paired, per fold
```

## Reproducibility
Fixed seeds (`SOLVER.SEED`), the fold file in `splits/` (speaker IDs and split of every session),
and the exact config of every fold in `models/<run>/fold_k/config.yaml`.
