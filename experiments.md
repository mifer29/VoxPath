# Experiments

One row per complete 5-fold run (numbers from `models/<run>/summary.md`, mean ± SD over folds).

| run | config / overrides | accuracy | macro F1 | UAR | notes |
|---|---|---|---|---|---|
| hubert_baseline | config/baseline.yml | 0.683 ± 0.025 | 0.577 ± 0.041 | 0.574 ± 0.038 | RQ0. Best epochs 3/5/9/11/22; val loss rises after ~5 epochs (overfitting) |
| probe hubert_pretrained L4 | probe.probe, frozen layer 4 | 0.679 | 0.600 ± 0.050 | 0.618 | RQ1, best layer (layers 3-4 peak, layer 12: 0.501) |
| probe praat | probe.probe, 13 Praat measures | 0.456 | 0.400 ± 0.040 | 0.416 | RQ1 reference; + duration 0.453 |
