# Confound analysis

Same 5 speaker-grouped folds; mean ± SD over test folds.

## A. What the layers encode (sex: balanced accuracy, chance 0.5; age / duration: R2)

| features | layer | sex bal. acc. | age R2 | age MAE (y) | duration R2 |
|---|---|---|---|---|---|
| hubert_baseline_ft | 0 | 0.967 ± 0.019 | 0.600 ± 0.031 | 8.7 | 0.936 ± 0.016 |
| hubert_baseline_ft | 1 | 0.976 ± 0.008 | 0.637 ± 0.040 | 8.2 | 0.940 ± 0.024 |
| hubert_baseline_ft | 2 | 0.983 ± 0.006 | 0.680 ± 0.027 | 7.7 | 0.928 ± 0.023 |
| hubert_baseline_ft | 3 | 0.979 ± 0.008 | 0.720 ± 0.022 | 7.2 | 0.918 ± 0.029 |
| hubert_baseline_ft | 4 | 0.979 ± 0.010 | 0.722 ± 0.027 | 7.1 | 0.906 ± 0.046 |
| hubert_baseline_ft | 5 | 0.978 ± 0.011 | 0.732 ± 0.024 | 7.0 | 0.910 ± 0.048 |
| hubert_baseline_ft | 6 | 0.978 ± 0.010 | 0.727 ± 0.036 | 7.1 | 0.875 ± 0.088 |
| hubert_baseline_ft | 7 | 0.972 ± 0.008 | 0.718 ± 0.035 | 7.1 | 0.875 ± 0.075 |
| hubert_baseline_ft | 8 | 0.962 ± 0.016 | 0.703 ± 0.037 | 7.2 | 0.875 ± 0.072 |
| hubert_baseline_ft | 9 | 0.957 ± 0.030 | 0.700 ± 0.039 | 7.3 | 0.834 ± 0.107 |
| hubert_baseline_ft | 10 | 0.965 ± 0.024 | 0.685 ± 0.050 | 7.4 | 0.769 ± 0.209 |
| hubert_baseline_ft | 11 | 0.959 ± 0.034 | 0.679 ± 0.069 | 7.5 | 0.802 ± 0.128 |
| hubert_baseline_ft | 12 | 0.949 ± 0.037 | 0.650 ± 0.084 | 7.7 | 0.753 ± 0.131 |
| hubert_pretrained | 0 | 0.967 ± 0.019 | 0.600 ± 0.031 | 8.7 | 0.937 ± 0.016 |
| hubert_pretrained | 1 | 0.976 ± 0.012 | 0.637 ± 0.038 | 8.2 | 0.944 ± 0.022 |
| hubert_pretrained | 2 | 0.980 ± 0.007 | 0.674 ± 0.021 | 7.8 | 0.933 ± 0.020 |
| hubert_pretrained | 3 | 0.981 ± 0.010 | 0.718 ± 0.022 | 7.2 | 0.932 ± 0.018 |
| hubert_pretrained | 4 | 0.975 ± 0.010 | 0.735 ± 0.027 | 7.0 | 0.927 ± 0.030 |
| hubert_pretrained | 5 | 0.978 ± 0.009 | 0.731 ± 0.030 | 7.1 | 0.933 ± 0.021 |
| hubert_pretrained | 6 | 0.966 ± 0.013 | 0.717 ± 0.054 | 7.2 | 0.900 ± 0.052 |
| hubert_pretrained | 7 | 0.971 ± 0.014 | 0.715 ± 0.052 | 7.2 | 0.914 ± 0.050 |
| hubert_pretrained | 8 | 0.960 ± 0.015 | 0.710 ± 0.036 | 7.3 | 0.911 ± 0.050 |
| hubert_pretrained | 9 | 0.973 ± 0.008 | 0.700 ± 0.045 | 7.5 | 0.898 ± 0.066 |
| hubert_pretrained | 10 | 0.972 ± 0.011 | 0.694 ± 0.042 | 7.5 | 0.897 ± 0.069 |
| hubert_pretrained | 11 | 0.972 ± 0.014 | 0.715 ± 0.030 | 7.2 | 0.898 ± 0.065 |
| hubert_pretrained | 12 | 0.968 ± 0.014 | 0.690 ± 0.050 | 7.6 | 0.882 ± 0.079 |

## B. 4-class probe from the confounds alone

| features | macro F1 | UAR | recall NP | HD | LA | RP |
|---|---|---|---|---|---|---|
| sex | 0.155 ± 0.013 | 0.349 | 0.00 | 0.79 | 0.61 | 0.00 |
| age | 0.450 ± 0.060 | 0.465 | 0.80 | 0.22 | 0.17 | 0.66 |
| duration | 0.349 ± 0.030 | 0.365 | 0.78 | 0.12 | 0.07 | 0.49 |
| sex + age + duration | 0.512 ± 0.048 | 0.524 | 0.79 | 0.39 | 0.43 | 0.50 |
| layer 4 | 0.600 ± 0.050 | 0.618 | 0.78 | 0.47 | 0.59 | 0.63 |
| layer 4 + sex + age + duration | 0.597 ± 0.064 | 0.617 | 0.78 | 0.44 | 0.62 | 0.63 |

## C. Stratified scores of the pooled test predictions

Age-matched subset: age >= 40 (class mean ages 52 to 61 y).

| run | subset | n | macro_f1 | recall_NP | recall_HD | recall_LA | recall_RP |
|---|---|---|---|---|---|---|---|
| hubert_baseline | all | 1181 | 0.579 | 0.855 | 0.402 | 0.455 | 0.583 |
| hubert_baseline | female | 732 | 0.564 | 0.851 | 0.429 | 0.288 | 0.657 |
| hubert_baseline | male | 449 | 0.549 | 0.861 | 0.302 | 0.562 | 0.446 |
| hubert_baseline | age >= 40 | 504 | 0.524 | 0.505 | 0.462 | 0.531 | 0.605 |
| hubert_l4_frozen | all | 1181 | 0.514 | 0.907 | 0.225 | 0.273 | 0.611 |
| hubert_l4_frozen | female | 732 | 0.449 | 0.906 | 0.267 | 0.019 | 0.650 |
| hubert_l4_frozen | male | 449 | 0.489 | 0.909 | 0.070 | 0.438 | 0.541 |
| hubert_l4_frozen | age >= 40 | 504 | 0.440 | 0.566 | 0.269 | 0.323 | 0.626 |
| hubert_l4_frozen_lr3e-3 | all | 1181 | 0.578 | 0.817 | 0.417 | 0.492 | 0.607 |
| hubert_l4_frozen_lr3e-3 | female | 732 | 0.577 | 0.832 | 0.509 | 0.250 | 0.686 |
| hubert_l4_frozen_lr3e-3 | male | 449 | 0.480 | 0.794 | 0.070 | 0.650 | 0.459 |
| hubert_l4_frozen_lr3e-3 | age >= 40 | 504 | 0.486 | 0.333 | 0.445 | 0.552 | 0.626 |
| hubert_layer4 | all | 1181 | 0.562 | 0.863 | 0.407 | 0.394 | 0.545 |
| hubert_layer4 | female | 732 | 0.541 | 0.832 | 0.491 | 0.212 | 0.599 |
| hubert_layer4 | male | 449 | 0.500 | 0.909 | 0.093 | 0.512 | 0.446 |
| hubert_layer4 | age >= 40 | 504 | 0.503 | 0.535 | 0.479 | 0.448 | 0.558 |
| probe hubert_pretrained layer_04 | all | 1181 | 0.603 | 0.782 | 0.466 | 0.591 | 0.630 |
| probe hubert_pretrained layer_04 | female | 732 | 0.617 | 0.798 | 0.571 | 0.404 | 0.693 |
| probe hubert_pretrained layer_04 | male | 449 | 0.496 | 0.758 | 0.070 | 0.713 | 0.514 |
| probe hubert_pretrained layer_04 | age >= 40 | 504 | 0.510 | 0.313 | 0.479 | 0.625 | 0.658 |
| probe hubert_baseline_ft layer_07 | all | 1181 | 0.591 | 0.793 | 0.475 | 0.492 | 0.621 |
| probe hubert_baseline_ft layer_07 | female | 732 | 0.569 | 0.791 | 0.509 | 0.288 | 0.672 |
| probe hubert_baseline_ft layer_07 | male | 449 | 0.567 | 0.798 | 0.349 | 0.625 | 0.527 |
| probe hubert_baseline_ft layer_07 | age >= 40 | 504 | 0.504 | 0.354 | 0.504 | 0.521 | 0.632 |

Shortcut baseline scored on the age >= 40 subset (pooled, trained on all ages): age alone 0.451 -> 0.270; sex + age + duration 0.515 -> 0.337.
