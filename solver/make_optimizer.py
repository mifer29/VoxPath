import math

import torch


def make_optimizer(cfg, model):
    """AdamW with three learning rates: BASE_LR for the backbone, BASE_LR*HEAD_LR_FACTOR for the head,
    BASE_LR*FUSION_LR_FACTOR for the layer-fusion logits. No weight decay on biases, norms and fusion logits."""
    head_ids = {id(p) for p in model.head_parameters()}
    fusion_ids = {id(p) for p in model.fusion_parameters()}
    scale = {"backbone": 1.0, "head": cfg.SOLVER.HEAD_LR_FACTOR, "fusion": cfg.SOLVER.FUSION_LR_FACTOR}
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        part = "fusion" if id(p) in fusion_ids else "head" if id(p) in head_ids else "backbone"
        no_decay = p.ndim < 2 or "layer_norm" in name or part == "fusion"
        key = (part, no_decay)
        if key not in groups:
            groups[key] = {"params": [], "name": "{}{}".format(part, "_nodecay" if no_decay else ""),
                           "weight_decay": 0.0 if no_decay else cfg.SOLVER.WEIGHT_DECAY,
                           "lr_scale": scale[part]}
        groups[key]["params"].append(p)
    for g in groups.values():
        g["lr"] = cfg.SOLVER.BASE_LR * g["lr_scale"]
    return torch.optim.AdamW(list(groups.values()), lr=cfg.SOLVER.BASE_LR)


class WarmupCosineLR(object):
    """Linear warm-up then cosine decay, evaluated at a fractional epoch t in [0, max_epochs]
    (stepped every iteration). lr(t) = BASE_LR * factor(t), applied as lr * group['lr_scale']."""

    def __init__(self, optimizer, base_lr, max_epochs, warmup_epochs, warmup_factor, min_lr_factor):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.max_epochs = max_epochs
        self.warmup_epochs = warmup_epochs
        self.warmup_factor = warmup_factor
        self.min_lr_factor = min_lr_factor

    def get_lr(self, t):
        if self.warmup_epochs > 0 and t < self.warmup_epochs:
            f = self.warmup_factor + (1.0 - self.warmup_factor) * t / self.warmup_epochs
        else:
            span = max(self.max_epochs - self.warmup_epochs, 1e-8)
            progress = min(max((t - self.warmup_epochs) / span, 0.0), 1.0)
            f = self.min_lr_factor + (1.0 - self.min_lr_factor) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.base_lr * f

    def step(self, t):
        lr = self.get_lr(t)
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g.get("lr_scale", 1.0)
        return lr


def create_scheduler(cfg, optimizer):
    return WarmupCosineLR(optimizer, cfg.SOLVER.BASE_LR, cfg.SOLVER.MAX_EPOCHS, cfg.SOLVER.WARMUP_EPOCHS,
                          cfg.SOLVER.WARMUP_FACTOR, cfg.SOLVER.MIN_LR_FACTOR)
