# probes/praat

Source: features/praat.csv. Logistic regression (balanced class weights), C by validation macro F1, refit on train + val; mean ± SD over 5 test folds.

| features | accuracy | macro_f1 | uar | recall_NP | recall_HD | recall_LA | recall_RP | macro_f1_F | macro_f1_M |
|---|---|---|---|---|---|---|---|---|---|
| praat | 0.456 ± 0.051 | 0.400 ± 0.040 | 0.416 ± 0.035 | 0.522 ± 0.093 | 0.328 ± 0.081 | 0.387 ± 0.099 | 0.427 ± 0.067 | 0.385 ± 0.062 | 0.343 ± 0.049 |
| praat+duration | 0.534 ± 0.041 | 0.453 ± 0.046 | 0.465 ± 0.050 | 0.647 ± 0.049 | 0.323 ± 0.056 | 0.411 ± 0.124 | 0.479 ± 0.075 | 0.453 ± 0.058 | 0.382 ± 0.054 |

Best by mean macro F1: **praat+duration** (0.453). Chosen C per fold and set: see results.csv.
