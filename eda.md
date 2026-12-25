# EDA: cohort and splits

Sources: `splits/cohort.csv`, `splits/durations.csv`, `splits/folds_seed1234.csv`.
All numbers below were computed from these files.

## 1. Size

- **1,181 audios**, one phrase recording per session (one row per session in each file).
- **1,085 distinct speakers**.
- **0.68 h** of audio in total (mean 2.08 s per clip).
- No missing values in `cohort.csv`, except `pathologies`, which is empty for all 634 healthy rows (expected).

### Sessions per speaker

| Sessions | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Speakers | 1018 | 47 | 15 | 2 | 2 | 1 |

94% of speakers have a single session.

## 2. Class balance

| Class | Label | Audios | Share | Speakers | Hours |
|---|---|---|---|---|---|
| NP (healthy) | 0 | 634 | 53.7% | 630 | 0.33 |
| HD | 1 | 204 | 17.3% | 190 | 0.12 |
| LA | 2 | 132 | 11.2% | 120 | 0.08 |
| RP | 3 | 211 | 17.9% | 154 | 0.15 |

- Healthy 634 vs pathological 547 (46.3%). Binary healthy/pathological is close to balanced. The 4-class problem is not: LA is the smallest class (132).
- Per-class speaker counts sum to 1,094, not 1,085, because **9 speakers appear in more than one class**.
- RP has the most repeat sessions (211 audios from 154 speakers).

### Speakers who appear in more than one class

| Speaker | Classes (sessions) |
|---|---|
| 64 | NP, HD |
| 74 | NP, RP |
| 101 | NP, HD |
| 120 | NP, HD x2 |
| 936 | NP, HD x2 |
| 1314 | HD, LA |
| 1695 | NP, HD |
| 1910 | LA, RP |
| 2126 | NP, HD |

Most of these are the same person recorded healthy and later (or earlier) with a disorder. They are fine for splitting as long as the grouping is by speaker (it is, see section 7), but the same voice appears under different labels.

## 3. Diagnoses (`pathologies`)

The first (class-defining) diagnosis matches the class: Rekurrensparese (RP, 211), Hyperfunktionelle Dysphonie (HD, 204), Laryngitis (LA, 132). The column also lists secondary diagnoses on some rows.

| Secondary / other diagnosis | Count |
|---|---|
| Reinke Ödem | 23 |
| Leukoplakie | 21 |
| Psychogene Dysphonie | 18 |
| Dysodie | 10 |
| Kontaktpachydermie | 10 |
| Phonationsknötchen | 9 |
| Vox senilis | 8 |
| Stimmlippenpolyp | 7 |
| Dysphonie | 7 |
| Diplophonie, Aryluxation | 2 each |
| 12 others (Fibrom, Monochorditis, Epiglottiskarzinom, Carcinoma in situ, ...) | 1 each |

### `sole` flag

`sole` is `True` for 1,056 rows and `False` for 125. I read it as "this is the only diagnosis", which fits the data: all healthy rows are `True`, and the `False` rows are all pathological.

| Class | sole = True | sole = False |
|---|---|---|
| NP | 634 | 0 |
| HD | 143 | 61 |
| LA | 82 | 50 |
| RP | 197 | 14 |

30% of HD and 38% of LA sessions carry a second diagnosis. RP is almost always a single diagnosis. This is my interpretation of the column name, not something documented in the files.

## 4. Demographics

### Sex

| Class | F | M | % F |
|---|---|---|---|
| NP | 382 | 252 | 60.3% |
| HD | 161 | 43 | 78.9% |
| LA | 52 | 80 | 39.4% |
| RP | 137 | 74 | 64.9% |
| All | 732 | 449 | 62.0% |

Sex is unevenly spread across classes. HD is about 79% female and LA is the only class with a male majority (61%).

### Age

| Class | n | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|---|
| NP | 634 | 28.4 | 12.1 | 9.6 | 22.9 | 84.9 |
| HD | 204 | 43.7 | 14.6 | 13.9 | 43.3 | 94.3 |
| LA | 132 | 50.4 | 14.6 | 12.2 | 51.9 | 77.9 |
| RP | 211 | 57.6 | 13.4 | 15.0 | 60.3 | 81.3 |
| All | 1181 | 38.7 | 17.6 | 9.6 | 34.2 | 94.3 |

Age is strongly confounded with class. Healthy speakers are about 29 years younger than RP speakers on average, and the healthy median (22.9) sits near the lower quartile of every pathological class. Within each class, males are older than females (for example NP: 31.9 vs 26.0 mean).

## 5. Audio properties

- **Sample rate:** all 1,181 files are 50,000 Hz originally (`orig_sr`), so there is no mixed-rate issue.

### Duration (seconds)

| Class | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| NP | 1.85 | 0.37 | 0.99 | 1.79 | 4.14 |
| HD | 2.20 | 0.53 | 1.33 | 2.13 | 5.13 |
| LA | 2.27 | 0.55 | 1.40 | 2.16 | 4.64 |
| RP | 2.51 | 0.67 | 1.22 | 2.35 | 6.36 |
| All | 2.08 | 0.55 | 0.99 | 1.96 | 6.36 |

- Percentiles (all): 1% = 1.31 s, 5% = 1.46 s, 95% = 3.11 s, 99% = 3.92 s.
- Clips are short. Pathological speech is slower, so duration also separates the classes (healthy shortest, RP longest).
- Duration correlates with age (r = 0.58), which fits the age confound above.

### Peak amplitude

| Class | Mean | Min | Max |
|---|---|---|---|
| NP | 0.679 | 0.169 | 1.024 |
| HD | 0.625 | 0.179 | 1.149 |
| LA | 0.686 | 0.327 | 1.023 |
| RP | 0.671 | 0.223 | 1.151 |

- **103 clips have peak >= 0.99**, so some audio is at or beyond full scale. Check whether this is clipping in the originals or a side effect of resampling before any normalization.
- No clip is near silent (none below 0.1).
- Mean peak is similar across classes (HD is slightly lower), so loudness is a weaker confound than age or duration.

## 6. Confounds to keep in mind

These are the main risks for interpreting results, especially for the probing and layer analyses:

1. **Age:** class order by age is NP < HD < LA < RP, the same order as the label. A model could partly learn age.
2. **Duration:** clip length follows the same ordering (NP shortest, RP longest).
3. **Sex:** HD is heavily female and LA is male-leaning.
4. **Repeat sessions:** RP in particular has several sessions per speaker.

If a probe for age, sex or duration scores well on the same features, that tells you how much of the class signal could be explained by them.

## 7. Folds (5-fold, seed 1234)

Fold = `test_fold` column. Stratified by class, grouped by speaker.

| Fold | Speakers | Audios | NP | HD | LA | RP | Hours | Mean age | F | M |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 219 | 237 | 127 | 41 | 26 | 43 | 0.138 | 38.7 | 139 | 98 |
| 1 | 216 | 236 | 127 | 41 | 26 | 42 | 0.134 | 38.4 | 146 | 90 |
| 2 | 216 | 236 | 126 | 41 | 27 | 42 | 0.138 | 39.1 | 157 | 79 |
| 3 | 217 | 236 | 127 | 41 | 26 | 42 | 0.137 | 38.0 | 139 | 97 |
| 4 | 217 | 236 | 127 | 40 | 27 | 42 | 0.135 | 39.3 | 151 | 85 |

- **No speaker appears in more than one test fold** (no speaker leakage).
- Folds are well balanced on size, class counts (differ by at most 1), duration and mean age.
- Sex is the least balanced: fold 2 is 66.5% female vs fold 0 at 58.6%. This is a small difference.
- The speaker total across folds is 1,085, matching the distinct speaker count.

### Train / val / test sizes per `split_f*` column

| Split column | Train | Val | Test |
|---|---|---|---|
| split_f0 | 809 | 135 | 237 |
| split_f1 | 810 | 135 | 236 |
| split_f2 | 810 | 135 | 236 |
| split_f3 | 810 | 135 | 236 |
| split_f4 | 810 | 135 | 236 |

Roughly 69% train, 11% val, 20% test per fold. I did not check class balance or speaker overlap inside the val sets.

## 8. Files and columns

- `cohort.csv`: session_id, speaker_id, label, class, sex, sole, pathologies, age, audio
- `durations.csv`: session_id, duration_s, orig_sr, peak
- `folds_seed1234.csv`: cohort columns plus test_fold, split_f0 .. split_f4

## 9. Not yet checked

- Class balance and speaker leakage inside the train/val split of each fold.
- Whether the 103 high-peak clips are true clipping.
- Audio content (spectral features, noise floor, recording conditions) and any per-class recording differences. Only metadata was analysed here.
