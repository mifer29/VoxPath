"""Re-run the test fold of a trained fold (train.py already does this at the end).

    python test.py --config_file config/baseline.yml DATASETS.FOLD 0
    python test.py --config_file models/hubert_baseline/fold_0/config.yaml     # exact config of the run
    python test.py --config_file config/baseline.yml DATASETS.FOLD 0 TEST.WEIGHT path/to/best.pth

Writes predictions.csv and test_metrics.json in LOG_ROOT/LOG_NAME/fold_<k>/.
"""
import argparse
import os

import torch

from config import cfg
from utils.logger import LOGGER_NAME, setup_logger

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HuBERT voice pathology test (one fold)")
    parser.add_argument("--config_file", default="config/baseline.yml", type=str)
    parser.add_argument("opts", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.config_file:
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.MODEL.DEVICE_ID)

    from data.build import build_loaders
    from model import make_model
    from processor.trainer import BEST_FILE, run_test
    from train import fold_dir

    if str(cfg.MODEL.DEVICE).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available (set MODEL.DEVICE cpu only for debugging)")
    output_dir = fold_dir(cfg)
    logger = setup_logger(LOGGER_NAME, output_dir, if_train=False)
    weight = cfg.TEST.WEIGHT or os.path.join(output_dir, BEST_FILE)
    logger.info("Testing {} on fold {}".format(weight, cfg.DATASETS.FOLD))

    loaders, class_weights = build_loaders(cfg, logger)
    model = make_model(cfg)
    run_test(cfg, model, loaders["test"], class_weights, output_dir, weight)
