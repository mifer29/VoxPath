# VoxPath: numbers for the report

Recorded 2026-12-21 from the console output of `prep.sh` and the fold 0 test log.

## 1. Cohort (`prep.build_cohort`, mode = cooccur)

Source: `summary.csv` bundled in `sbvoicedb` (2225 sessions, 1853 speakers).

### How 2225 sessions became 1181

| step | sessions |
|---|---|
| all sessions in `summary.csv` | 2225 |
| dropped: other pathology only (none of the 3 target labels) | 799 |
| dropped: 2+ target labels (ambiguous class) | 9 |
| cohort before the audio check | 1417 |
| dropped: no file `<id>-phrase.wav` (NP 235, HD 1) | 236 |
| **final cohort** | **1181 sessions, 1085 speakers** |

Pathological sessions: 1356 - 799 - 9 = 548 = 205 (HD) + 132 (LA) + 211 (RP); 1 HD session has no audio, so HD = 204.
Nonpathological: 869 raw sessions - 235 without a sentence file = 634.

### Class counts vs Walter et al.

| class | ours | Walter et al. | of which sole pathology | F | M | % female | mean age (y) |
|---|---|---|---|---|---|---|---|
| NP | 634 | 634 | 634 | 382 | 252 | 60.3 | 28.4 |
| HD | 204 | 212 | 143 | 161 | 43 | 78.9 | 43.7 |
| LA | 132 | 140 | 82 | 52 | 80 | 39.4 | 50.4 |
| RP | 211 | 213 | 197 | 137 | 74 | 64.9 | 57.6 |
| **All** | **1181** | **1199** | **1056** | **732** | **449** | **62.0** | **38.7** |

- Label strings used (exact match in `Pathologien`): `Hyperfunktionelle Dysphonie` (HD), `Laryngitis` (LA), `Rekurrensparese` (RP). NP = `AufnahmeTyp == n`.
- Near-miss tokens printed as a warning and **not** used: `Funktionelle Dysphonie` (112), `Dysphonie` (101), `Psychogene Dysphonie` (91), `Spasmodische Dysphonie` (64), `Hypofunktionelle Dysphonie` (16), `Hypotone Dysphonie` (5), `Juvenile Dysphonie` (1), `Dysplastische Dysphonie` (1).
- Speakers with more than one session: 67. Speakers whose sessions fall in different classes: 9 (folds are grouped by speaker, so no speaker is in both train and test).

## 2. Recordings

- All 1181 recordings: original sample rate 50 kHz, cached as 16 kHz mono (`../cache/svd_phrase_16k.h5`, `splits/durations.csv`).
- 1 recording shorter than 1 s (session 810).
- `INPUT.MAX_SECONDS = 4.0` (99th percentile 3.92 s, rounded up to 0.5 s); 0.9% of the clips are cropped.

Duration in seconds per class:

| class | n | mean | std | min | 5% | 50% | 95% | 99% | max |
|---|---|---|---|---|---|---|---|---|---|
| NP | 634 | 1.85 | 0.37 | 0.99 | 1.39 | 1.79 | 2.48 | 3.21 | 4.14 |
| HD | 204 | 2.20 | 0.53 | 1.33 | 1.48 | 2.13 | 3.09 | 3.60 | 5.13 |
| LA | 132 | 2.27 | 0.55 | 1.40 | 1.56 | 2.16 | 3.26 | 3.75 | 4.64 |
| RP | 211 | 2.51 | 0.67 | 1.22 | 1.78 | 2.35 | 3.82 | 4.54 | 6.36 |
| All | 1181 | 2.08 | 0.55 | 0.99 | 1.46 | 1.96 | 3.11 | 3.92 | 6.36 |

## 3. Folds (`prep.make_folds`, seed 1234)

Speaker-independent stratified 5-fold CV (`StratifiedGroupKFold`, groups = `SprecherID`), plus a speaker-disjoint validation split inside every training fold. File: `splits/folds_seed1234.csv`.

Sessions per class as train / val / test:

| fold | NP | HD | LA | RP | test total |
|---|---|---|---|---|---|
| 0 | 435 / 72 / 127 | 140 / 23 / 41 | 90 / 16 / 26 | 144 / 24 / 43 | 237 |
| 1 | 435 / 72 / 127 | 140 / 23 / 41 | 90 / 16 / 26 | 145 / 24 / 42 | 236 |
| 2 | 435 / 73 / 126 | 140 / 23 / 41 | 90 / 15 / 27 | 145 / 24 / 42 | 236 |
| 3 | 435 / 72 / 127 | 140 / 23 / 41 | 90 / 16 / 26 | 145 / 24 / 42 | 236 |
| 4 | 434 / 73 / 127 | 141 / 23 / 40 | 90 / 15 / 27 | 145 / 24 / 42 | 236 |

## 4. RQ0 baseline: fold 0 only (preliminary, single fold)

Model and settings from `config/baseline.yml`: HuBERT base (`facebook/hubert-base-ls960`), CNN encoder frozen, last layer, masked mean pooling, linear head, class-weighted cross-entropy, AdamW, base LR 3e-5 (head x10), 30 epochs max, 3 warm-up epochs, batch 16, early stopping on validation macro F1 with patience 8, seed 1234.
**TO FILL:** command-line overrides you actually used (device, `SOLVER.IMS_PER_BATCH`, `SOLVER.GRAD_ACCUM`) and the training time.

- Best checkpoint at epoch 3; early stopping ended the run at epoch 11.
- Training time per epoch on the M1 (8 GB, CPU): 387 s (epoch 1, training only).

Test fold 0 (n = 237):

| metric | value |
|---|---|
| accuracy | 0.662 |
| macro F1 | 0.548 |
| UAR | 0.544 |
| F1 by sex | F = 0.491 (n = 139), M = 0.488 (n = 98) |

Confusion matrix (rows = true class, columns = predicted):

| true \ pred | NP | HD | LA | RP |
|---|---|---|---|---|
| NP | 111 | 6 | 10 | 0 |
| HD | 19 | 16 | 3 | 3 |
| LA | 7 | 4 | 14 | 1 |
| RP | 9 | 8 | 10 | 16 |

Per class:

| class | n | recall | precision | F1 |
|---|---|---|---|---|
| NP | 127 | 0.87 | 0.76 | 0.81 |
| HD | 41 | 0.39 | 0.47 | 0.43 |
| LA | 26 | 0.54 | 0.38 | 0.44 |
| RP | 43 | 0.37 | 0.80 | 0.51 |

## 4b. RQ0 baseline: all 5 folds (`models/hubert_baseline`)

Test folds cover all 1181 sessions once. Majority-class ("always NP") accuracy: 0.537.

| metric | mean ± SD over folds | pooled |
|---|---|---|
| accuracy | 0.683 ± 0.025 | 0.683 |
| macro F1 | 0.577 ± 0.041 | 0.579 |
| UAR | 0.574 ± 0.038 | 0.574 |
| recall NP | 0.855 ± 0.064 | 0.855 |
| recall HD | 0.402 ± 0.147 | 0.402 |
| recall LA | 0.455 ± 0.080 | 0.455 |
| recall RP | 0.584 ± 0.145 | 0.583 |
| macro F1, F | 0.547 ± 0.032 | 0.564 (n = 732) |
| macro F1, M | 0.547 ± 0.091 | 0.549 (n = 449) |

Per fold:

| fold | n | accuracy | macro F1 | UAR | best epoch / epochs run |
|---|---|---|---|---|---|
| 0 | 237 | 0.662 | 0.548 | 0.544 | 3 / 11 |
| 1 | 236 | 0.653 | 0.560 | 0.565 | 5 / 13 |
| 2 | 236 | 0.691 | 0.538 | 0.541 | 9 / 17 |
| 3 | 236 | 0.699 | 0.634 | 0.632 | 11 / 19 |
| 4 | 236 | 0.712 | 0.604 | 0.589 | 22 / 30 |

Pooled confusion matrix (rows = true, columns = predicted):

| true \ pred | NP | HD | LA | RP |
|---|---|---|---|---|
| NP | 542 | 69 | 19 | 4 |
| HD | 66 | 82 | 20 | 36 |
| LA | 23 | 29 | 60 | 20 |
| RP | 19 | 37 | 32 | 123 |

Pooled F1 per class: NP 0.84, HD 0.39, LA 0.46, RP 0.62.

Comparison with Walter et al. (0.72 / 0.63, single 80:20 split): about 4 points lower in accuracy and 5 in macro F1. The best fold (3) matches their F1; the gap is about 1.3 fold SDs. Recalls agree for NP (0.85 vs 0.85) and LA (0.45 vs 0.43); the gap comes from RP (0.58 vs 0.74) and HD (0.40 vs 0.48). Likely contributors: 5-fold CV vs one split, model selection on a separate validation split (they describe none), 18 fewer pathological sessions.
Training curves: validation loss is lowest around epochs 3 to 6 and then rises while training loss goes to ~0 (overfitting); validation macro F1 is noisy between epochs.

## 4c. RQ1: linear probes on frozen features (`probes/`)

Logistic regression (balanced class weights), C from {1e-4 .. 10} by validation macro F1, refit on train + val, same 5 folds. HuBERT: masked mean over the sentence of each hidden state of `facebook/hubert-base-ls960` (eval mode, clip cropped to 4 s). Praat: F0 mean / SD / range (st), jitter local / RAP / PPQ5, shimmer local / APQ3 / APQ5 / APQ11, HNR, CPPS (Robust fit), voiced fraction; measured on the sentence (connected speech), range 75-600 Hz.

| features | macro F1 | accuracy | UAR | recall NP / HD / LA / RP |
|---|---|---|---|---|
| Praat (13 measures) | 0.400 ± 0.040 | 0.456 | 0.416 | 0.52 / 0.33 / 0.39 / 0.43 |
| Praat + duration | 0.453 ± 0.046 | 0.534 | 0.465 | 0.65 / 0.32 / 0.41 / 0.48 |
| HuBERT layer 0 | 0.529 ± 0.042 | 0.616 | 0.543 | 0.74 / 0.41 / 0.50 / 0.52 |
| HuBERT layer 3 | 0.597 ± 0.063 | 0.675 | 0.615 | 0.78 / 0.43 / 0.62 / 0.63 |
| **HuBERT layer 4** | **0.600 ± 0.050** | 0.679 | 0.618 | 0.78 / 0.47 / 0.59 / 0.63 |
| HuBERT layer 8 | 0.544 ± 0.038 | 0.629 | 0.556 | 0.75 / 0.38 / 0.49 / 0.60 |
| HuBERT layer 12 | 0.501 ± 0.065 | 0.594 | 0.515 | 0.72 / 0.35 / 0.44 / 0.55 |
| (RQ0 fine-tuned, last layer) | 0.577 ± 0.041 | 0.683 | 0.574 | 0.86 / 0.40 / 0.46 / 0.58 |

All 13 layers: `probes/hubert_pretrained/summary.md`, plot `layers.png`. Layer 4 vs RQ0 per fold: 0.587/0.598/0.541/0.680/0.595 vs 0.548/0.560/0.538/0.634/0.604 (probe higher in 4 of 5 folds).
Duration alone adds 5 points of macro F1 to Praat: sentence length is a confound (section 6).

## 5. Reference: Walter et al. 2026 (JMIR), HuBERT, 4-class (VDC)

Single speaker-level stratified 80:20 split (959 train, 240 test), 100 epochs, batch 8, LR 1e-4, class-weighted loss, no validation split or early stopping described in the training section.

- Median accuracy 0.72, median F1 0.63.
- Recalls read from their Figure 5 (HuBERT): NP 108/127 = 0.85, RP 32/43 = 0.74, HD 20/42 = 0.48, LA 12/28 = 0.43.

## 6. Confounds visible in the cohort (to check or report)

- **Age:** mean age is 28.4 y for NP against 50.4 (LA) and 57.6 (RP).
- **Sex:** 79% female in HD, 39% female in LA, 60% in NP.
- **Duration:** mean sentence length rises from 1.85 s (NP) to 2.51 s (RP).

## 7. Still to record

- Paired comparisons between runs (same folds).
- RQ2 and RQ3 results; age / sex / duration confound probes.
