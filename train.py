"""Train one fold, then evaluate its best checkpoint on the test fold.

    python train.py --config_file config/baseline.yml DATASETS.FOLD 0
    nohup bash run.sh > run.out 2>&1 &          # all 5 folds + aggregation

Outputs in LOG_ROOT/LOG_NAME/fold_<k>/: config.yaml, train_log.txt, history.csv, best.pth,
train_summary.json, predictions.csv, test_metrics.json.
"""
import argparse
import os
import random

import numpy as np
import torch

from config import cfg
from utils.logger import LOGGER_NAME, setup_logger


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def fold_dir(cfg):
    return os.path.join(cfg.LOG_ROOT, cfg.LOG_NAME, "fold_{}".format(cfg.DATASETS.FOLD))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HuBERT voice pathology training (one fold)")
    parser.add_argument("--config_file", default="config/baseline.yml", type=str)
    parser.add_argument("opts", help="config overrides as KEY VALUE pairs", default=None, nargs=argparse.REMAINDER)
    args = parser.parse_args()

    if args.config_file:
        cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    # must be set before CUDA is initialised
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.MODEL.DEVICE_ID)

    from data.build import build_loaders
    from model import count_parameters, make_model
    from processor.trainer import BEST_FILE, RESUME_FILE, do_train, make_grad_scaler, run_test
    from solver import create_scheduler, make_optimizer

    if str(cfg.MODEL.DEVICE).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available (set MODEL.DEVICE cpu only for debugging)")
    set_seed(cfg.SOLVER.SEED)
    output_dir = fold_dir(cfg)
    os.makedirs(output_dir, exist_ok=True)
    logger = setup_logger(LOGGER_NAME, output_dir, if_train=True)
    logger.info("=" * 80)
    logger.info("Output dir: {}".format(output_dir))
    logger.info(args)
    logger.info("Running with config:\n{}".format(cfg))
    with open(os.path.join(output_dir, "config.yaml"), "w") as f:
        f.write(cfg.dump())  # the exact config of this run, next to its checkpoint
    if torch.cuda.is_available():
        logger.info("GPU: {}".format(torch.cuda.get_device_name(0)))

    loaders, class_weights = build_loaders(cfg, logger)
    model = make_model(cfg)
    model.to(cfg.MODEL.DEVICE)  # before the optimizer, so a resumed optimizer state lands on the GPU
    total, trainable = count_parameters(model)
    logger.info("Parameters: {:.1f}M total, {:.1f}M trainable".format(total / 1e6, trainable / 1e6))
    optimizer = make_optimizer(cfg, model)
    for g in optimizer.param_groups:
        logger.info("  param group {:18s} {:4d} tensors, lr x{:g}, wd {:g}".format(
            g["name"], len(g["params"]), g["lr_scale"], g["weight_decay"]))
    scheduler = create_scheduler(cfg, optimizer)
    scaler = make_grad_scaler(cfg)

    resume_state = None
    if cfg.SOLVER.RESUME:
        resume_state = torch.load(cfg.SOLVER.RESUME, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_state["state_dict"])
        optimizer.load_state_dict(resume_state["optimizer"])
        scaler.load_state_dict(resume_state["scaler"])
        logger.info("Resumed from {} (epoch {})".format(cfg.SOLVER.RESUME, resume_state["epoch"]))
    elif os.path.exists(os.path.join(output_dir, RESUME_FILE)):
        # refuse to start over: the new run would delete the resume file when it finishes
        last = os.path.join(output_dir, RESUME_FILE)
        logger.error("{} exists: an earlier run of this fold was interrupted. Continue it with\n"
                     "    SOLVER.RESUME {}\nor delete the file to start this fold from scratch.".format(last, last))
        raise SystemExit(1)

    do_train(cfg, model, loaders, optimizer, scheduler, class_weights, scaler, output_dir, resume_state)

    if cfg.TEST.AFTER_TRAIN:
        run_test(cfg, model, loaders["test"], class_weights, output_dir, os.path.join(output_dir, BEST_FILE))
