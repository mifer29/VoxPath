import numpy as np
import torch
from torch.utils.data import DataLoader

from .labels import CLASSES, NUM_CLASSES
from .svd_dataset import SVDDataset


def _seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)


def class_weights(labels):
    """w_c = N / (C * n_c): a balanced set gives all ones"""
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    if (counts == 0).any():
        raise ValueError("a class has no training samples: {}".format(dict(zip(CLASSES, counts))))
    return torch.tensor(len(labels) / (NUM_CLASSES * counts), dtype=torch.float32)


def make_loader(cfg, dataset, train):
    g = torch.Generator()
    g.manual_seed(cfg.SOLVER.SEED)
    return DataLoader(
        dataset,
        batch_size=cfg.SOLVER.IMS_PER_BATCH if train else cfg.TEST.IMS_PER_BATCH,
        shuffle=train,
        drop_last=False,
        num_workers=cfg.DATALOADER.NUM_WORKERS,
        pin_memory=str(cfg.MODEL.DEVICE).startswith("cuda"),
        worker_init_fn=_seed_worker,
        generator=g,
    )


def build_loaders(cfg, logger=None):
    """train / val / test loaders of fold cfg.DATASETS.FOLD, plus the class weights"""
    sets = {s: SVDDataset(cfg, s) for s in ("train", "val", "test")}
    if logger:
        for s, ds in sets.items():
            counts = np.bincount(ds.labels, minlength=NUM_CLASSES)
            logger.info("fold {} {:5s}: {:4d} recordings, {} speakers | {} | cropped to {:.1f}s: {}".format(
                cfg.DATASETS.FOLD, s, len(ds), ds.meta.speaker_id.nunique(),
                " ".join("{}={}".format(c, n) for c, n in zip(CLASSES, counts)),
                cfg.INPUT.MAX_SECONDS, ds.n_cropped))
    loaders = {s: make_loader(cfg, ds, train=(s == "train")) for s, ds in sets.items()}
    weights = class_weights(sets["train"].labels) if cfg.SOLVER.CLASS_WEIGHTED else torch.ones(NUM_CLASSES)
    return loaders, weights


def build_test_loader(cfg, split="test"):
    ds = SVDDataset(cfg, split)
    return make_loader(cfg, ds, train=False)
