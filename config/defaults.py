"""Default configuration. Every option can be overridden from a YAML file (--config_file)
or from the command line as KEY VALUE pairs:

    python train.py --config_file config/baseline.yml DATASETS.FOLD 3 SOLVER.BASE_LR 0.00002

YAML note: write small floats with a dot (0.00003 or 3.0e-5). PyYAML reads "3e-5" as a
string and yacs then raises a type-mismatch error.
Relative paths are relative to the repo folder (run everything from there).
"""
from yacs.config import CfgNode as CN

_C = CN()

# -----------------------------------------------------------------------------
# MODEL
# -----------------------------------------------------------------------------
_C.MODEL = CN()
_C.MODEL.DEVICE = "cuda"
# GPU index exported as CUDA_VISIBLE_DEVICES
_C.MODEL.DEVICE_ID = "0"
# Hugging Face id of the backbone, or a local folder with config.json + weights
_C.MODEL.PRETRAINED = "facebook/hubert-base-ls960"
# 'pretrained': load the weights. 'random': same architecture, random init (debug / sanity check only)
_C.MODEL.PRETRAIN_CHOICE = "pretrained"
# Freeze the CNN feature encoder (standard when fine-tuning HuBERT/wav2vec2 on small data)
_C.MODEL.FREEZE_FEATURE_ENCODER = True
# Freeze the whole backbone: only the head (and fusion weights) train -> a linear probe
_C.MODEL.FREEZE_BACKBONE = False
# Partial fine-tuning: freeze everything up to and including transformer layer N (feature projection,
# positional conv, input LayerNorm, masked-time embedding, layers 1..N); layers N+1..12 train. 0 = off
_C.MODEL.FREEZE_LAYERS = 0
# Which hidden state feeds the head: 0 = CNN+positional output, 12 = last transformer layer, -1 = last
_C.MODEL.LAYER = -1
# RQ3: softmax-weighted sum of all hidden states instead of a single one (overrides MODEL.LAYER)
_C.MODEL.LAYER_FUSION = False
# Head: dropout -> [Linear(D, HEAD_HIDDEN) -> GELU -> dropout] -> Linear(., 4). HEAD_HIDDEN 0 = linear head
_C.MODEL.HEAD_HIDDEN = 0
_C.MODEL.HEAD_DROPOUT = 0.1
# Overrides of the HuBERT config (the hubert-base-ls960 values are 0.1 / 0.05 / 0.1)
_C.MODEL.LAYERDROP = 0.05
# SpecAugment-style time masking inside HuBERT during training (0 = off)
_C.MODEL.MASK_TIME_PROB = 0.05
_C.MODEL.HIDDEN_DROPOUT = 0.1
# Gradient checkpointing (only needed if memory runs out)
_C.MODEL.GRAD_CKPT = False

# -----------------------------------------------------------------------------
# INPUT
# -----------------------------------------------------------------------------
_C.INPUT = CN()
_C.INPUT.SAMPLE_RATE = 16000
# Every clip is cropped / zero-padded to this length. Set it from the output of prep/cache_audio.py
_C.INPUT.MAX_SECONDS = 4.0
# Crop position when a clip is longer than MAX_SECONDS: random in training, from the start in val/test
_C.INPUT.RANDOM_CROP = True
# Per-utterance zero-mean / unit-variance (on the real samples only). hubert-base was pre-trained
# WITHOUT normalisation (fairseq normalize: false), so keep it off for that checkpoint
_C.INPUT.NORMALIZE = False

# -----------------------------------------------------------------------------
# DATASETS
# -----------------------------------------------------------------------------
_C.DATASETS = CN()
# Written by prep/make_folds.py
_C.DATASETS.FOLDS_FILE = "splits/folds_seed1234.csv"
# Written by prep/cache_audio.py
_C.DATASETS.H5 = "../cache/svd_phrase_16k.h5"
# Test fold used by train.py / test.py (0 .. N_FOLDS-1)
_C.DATASETS.FOLD = 0
# Only for analysis runs: restrict training to one sex ('F', 'M' or '' = both)
_C.DATASETS.SEX = ""

# -----------------------------------------------------------------------------
# DATALOADER
# -----------------------------------------------------------------------------
_C.DATALOADER = CN()
# All audio of a fold is loaded into RAM (~0.3 GB), so workers are not needed
_C.DATALOADER.NUM_WORKERS = 0

# -----------------------------------------------------------------------------
# SOLVER
# -----------------------------------------------------------------------------
_C.SOLVER = CN()
_C.SOLVER.BASE_LR = 0.00003
# LR of the head = BASE_LR * HEAD_LR_FACTOR
_C.SOLVER.HEAD_LR_FACTOR = 10.0
# LR of the 13 layer-fusion logits = BASE_LR * FUSION_LR_FACTOR (3e-3 by default: with the head LR
# they would barely move away from uniform within a run)
_C.SOLVER.FUSION_LR_FACTOR = 100.0
_C.SOLVER.WEIGHT_DECAY = 0.01
_C.SOLVER.MAX_EPOCHS = 30
# Linear warm-up from WARMUP_FACTOR*lr, then cosine decay to MIN_LR_FACTOR*lr (stepped per iteration)
_C.SOLVER.WARMUP_EPOCHS = 3
_C.SOLVER.WARMUP_FACTOR = 0.01
_C.SOLVER.MIN_LR_FACTOR = 0.01
_C.SOLVER.IMS_PER_BATCH = 16
# Gradient accumulation steps (effective batch = IMS_PER_BATCH * GRAD_ACCUM)
_C.SOLVER.GRAD_ACCUM = 1
# Inverse-frequency class weights in the cross-entropy, computed on the training split
_C.SOLVER.CLASS_WEIGHTED = True
_C.SOLVER.LABEL_SMOOTH = 0.0
# FP16 autocast + GradScaler (Turing GPUs such as the RTX 2080 have no BF16)
_C.SOLVER.AMP = True
# Gradient-norm clipping (0 = off)
_C.SOLVER.GRAD_CLIP = 1.0
# Early stopping on validation macro F1 (ties broken by lower validation loss)
_C.SOLVER.PATIENCE = 8
# Write checkpoint_last.pth (model + optimizer, for resuming) every CHECKPOINT_PERIOD epochs
_C.SOLVER.CHECKPOINT_PERIOD = 5
_C.SOLVER.LOG_PERIOD = 20
_C.SOLVER.SEED = 1234
# Path to a checkpoint_last.pth written by an interrupted run, to resume it
_C.SOLVER.RESUME = ""
# Debug: cap the number of iterations per epoch (0 = no cap)
_C.SOLVER.MAX_ITERS_PER_EPOCH = 0

# -----------------------------------------------------------------------------
# TEST
# -----------------------------------------------------------------------------
_C.TEST = CN()
_C.TEST.IMS_PER_BATCH = 32
# Weights used by test.py ('' -> <output dir>/best.pth)
_C.TEST.WEIGHT = ""
# Run the test fold at the end of train.py
_C.TEST.AFTER_TRAIN = True

# -----------------------------------------------------------------------------
# Misc
# -----------------------------------------------------------------------------
# Everything of a run goes to LOG_ROOT/LOG_NAME/fold_<k>/
_C.LOG_ROOT = "models/"
_C.LOG_NAME = "hubert_baseline"
