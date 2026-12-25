# Experiments

One row per complete 5-fold run (numbers from `models/<run>/summary.md`, mean ± SD over folds).

| run | config / overrides | accuracy | macro F1 | UAR | notes |
|---|---|---|---|---|---|
| hubert_baseline | config/baseline.yml | 0.683 ± 0.025 | 0.577 ± 0.041 | 0.574 ± 0.038 | RQ0. Best epochs 3/5/9/11/22; val loss rises after ~5 epochs (overfitting) |
| probe hubert_pretrained L4 | probe.probe, frozen layer 4 | 0.679 | 0.600 ± 0.050 | 0.618 | RQ1, best layer (layers 3-4 peak, layer 12: 0.501) |
| probe praat | probe.probe, 13 Praat measures | 0.456 | 0.400 ± 0.040 | 0.416 | RQ1 reference; + duration 0.453 |
| probe hubert_baseline_ft | probe.probe on RQ0 models | 0.674 (L7) | 0.593 ± 0.049 (L7) | 0.596 | RQ2: upper layers +0.03 to +0.07, CKA drops from 0.89 (L4) to 0.32 (L12) |
| hubert_l4_frozen | LAYER 4, FREEZE_BACKBONE True | 0.666 ± 0.039 | 0.508 ± 0.072 | 0.505 ± 0.063 | RQ3; head undertrained at RQ0 LR (train loss 1.15 after 30 ep) |
| hubert_l4_frozen_lr3e-3 | + SOLVER.BASE_LR 0.0003 | 0.674 ± 0.048 | 0.568 ± 0.081 | 0.584 ± 0.077 | RQ3; >= baseline in 4/5 folds; fold 2 LA test recall 0.04 |
| hubert_layer4 | LAYER 4 (fine-tuned) | 0.675 ± 0.034 | 0.560 ± 0.035 | 0.552 ± 0.032 | RQ3; below baseline 4/5 folds, below frozen L4 4/5; overfits |
| shortcut sex+age+duration | probe.confounds part B | | 0.512 ± 0.048 | | confounds only; 0.337 on age >= 40 subset |
| hubert_freeze4 | FREEZE_LAYERS 4 | 0.679 ± 0.034 | 0.573 ± 0.037 | 0.569 ± 0.037 | RQ3; = baseline (-0.003, 2/5 folds up); overfits |
