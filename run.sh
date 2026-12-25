#!/bin/bash
# RQ0 baseline: train + test all 5 folds, then aggregate.
#   nohup bash run.sh > run.out 2>&1 &
#   tail -f run.out
# Other runs (extra KEY VALUE overrides go at the end):
#   CONFIG=config/baseline.yml RUN=hubert_fusion nohup bash run.sh MODEL.LAYER_FUSION True > fusion.out 2>&1 &
# RQ3 runs:
#   RUN=hubert_layer4    nohup bash run.sh MODEL.LAYER 4 > layer4.out 2>&1 &
#   RUN=hubert_l4_frozen nohup bash run.sh MODEL.LAYER 4 MODEL.FREEZE_BACKBONE True > l4_frozen.out 2>&1 &
#   RUN=hubert_freeze4   nohup bash run.sh MODEL.FREEZE_LAYERS 4 > freeze4.out 2>&1 &
# Restart from fold 2 (folds 0-1 already done):
#   FIRST=2 nohup bash run.sh > run.out 2>&1 &
set -e
CONFIG=${CONFIG:-config/baseline.yml}
RUN=${RUN:-hubert_baseline}
FIRST=${FIRST:-0}

for k in $(seq "$FIRST" 4); do
  echo "=========== fold $k ==========="
  python train.py --config_file "$CONFIG" DATASETS.FOLD "$k" LOG_NAME "$RUN" "$@"
done
python evaluate.py --run "models/$RUN"
