import json
import logging
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from data.labels import CLASSES
from utils.logger import LOGGER_NAME
from utils.metrics import compute_metrics, format_metrics

RESUME_FILE = "checkpoint_last.pth"
BEST_FILE = "best.pth"


def use_amp(cfg):
    return cfg.SOLVER.AMP and str(cfg.MODEL.DEVICE).startswith("cuda")


def make_grad_scaler(cfg):
    try:
        return torch.amp.GradScaler("cuda", enabled=use_amp(cfg))
    except (AttributeError, TypeError):  # torch < 2.3
        return torch.cuda.amp.GradScaler(enabled=use_amp(cfg))


def autocast(cfg):
    device = "cuda" if str(cfg.MODEL.DEVICE).startswith("cuda") else "cpu"
    return torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp(cfg))


def to_device(batch, device):
    return batch["wav"].to(device, non_blocking=True), batch["length"].to(device), batch["label"].to(device)


@torch.no_grad()
def predict(cfg, model, loader):
    """logits (N, C), labels (N,), dataset indices (N,) for a whole loader"""
    model.eval()
    logits, labels, idx = [], [], []
    for batch in loader:
        wav, lengths, y = to_device(batch, cfg.MODEL.DEVICE)
        with autocast(cfg):
            out = model(wav, lengths)
        logits.append(out.float().cpu())
        labels.append(batch["label"])
        idx.append(batch["index"])
    return torch.cat(logits).numpy(), torch.cat(labels).numpy(), torch.cat(idx).numpy()


def evaluate(cfg, model, loader, class_weights):
    logits, y, idx = predict(cfg, model, loader)
    loss = F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(y), weight=class_weights.cpu(),
                           label_smoothing=cfg.SOLVER.LABEL_SMOOTH).item()
    sex = loader.dataset.meta["sex"].values[idx]
    metrics = compute_metrics(y, logits.argmax(1), sex=sex)
    return loss, metrics, logits, idx


def save_predictions(path, dataset, logits, idx, fold):
    meta = dataset.meta.iloc[idx].reset_index(drop=True)
    cols = [c for c in ("session_id", "speaker_id", "sex", "age", "sole", "label", "class") if c in meta.columns]
    df = meta[cols].copy()
    df.insert(0, "fold", fold)
    df["pred"] = logits.argmax(1)
    df["pred_class"] = [CLASSES[p] for p in df["pred"]]
    probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
    for c, name in enumerate(CLASSES):
        df["logit_" + name] = logits[:, c]
    for c, name in enumerate(CLASSES):
        df["prob_" + name] = probs[:, c]
    df.to_csv(path, index=False)


def _rng_state():
    return {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(s):
    torch.set_rng_state(s["torch"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def do_train(cfg, model, loaders, optimizer, scheduler, class_weights, scaler, output_dir, resume_state=None):
    logger = logging.getLogger(LOGGER_NAME)
    device = cfg.MODEL.DEVICE
    weights = class_weights.to(device)
    train_loader = loaders["train"]
    n_iters = len(train_loader)
    if cfg.SOLVER.MAX_ITERS_PER_EPOCH > 0:
        n_iters = min(n_iters, cfg.SOLVER.MAX_ITERS_PER_EPOCH)
    accum = max(1, cfg.SOLVER.GRAD_ACCUM)

    st = {"epoch": 0, "best_f1": -1.0, "best_loss": float("inf"), "best_epoch": 0, "bad_epochs": 0, "history": []}
    if resume_state is not None:
        for k in st:
            st[k] = resume_state[k]
        _set_rng_state(resume_state["rng"])
    logger.info("Class weights: {}".format(" ".join("{}={:.2f}".format(c, w) for c, w in zip(CLASSES, class_weights))))
    logger.info("Start training: {} iterations/epoch, epochs {}..{}".format(n_iters, st["epoch"] + 1, cfg.SOLVER.MAX_EPOCHS))

    for epoch in range(st["epoch"] + 1, cfg.SOLVER.MAX_EPOCHS + 1):
        model.train()
        t0 = time.time()
        loss_sum, correct, seen = 0.0, 0, 0
        optimizer.zero_grad(set_to_none=True)
        for it, batch in enumerate(train_loader):
            if it >= n_iters:
                break
            lr = scheduler.step(epoch - 1 + it / n_iters)
            wav, lengths, y = to_device(batch, device)
            with autocast(cfg):
                logits = model(wav, lengths)
            loss = F.cross_entropy(logits.float(), y, weight=weights, label_smoothing=cfg.SOLVER.LABEL_SMOOTH)
            scaler.scale(loss / accum).backward()
            if (it + 1) % accum == 0 or it + 1 == n_iters:
                if cfg.SOLVER.GRAD_CLIP > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.SOLVER.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
            if (it + 1) % cfg.SOLVER.LOG_PERIOD == 0:
                logger.info("Epoch[{}] Iter[{}/{}] loss {:.4f} acc {:.3f} lr {:.2e}".format(
                    epoch, it + 1, n_iters, loss_sum / seen, correct / seen, lr))
        train_time = time.time() - t0

        val_loss, val_m, _, _ = evaluate(cfg, model, loaders["val"], class_weights)
        logger.info("Epoch {} done in {:.0f}s | train loss {:.4f} acc {:.3f} | val loss {:.4f} | {}".format(
            epoch, train_time, loss_sum / seen, correct / seen, val_loss, format_metrics(val_m)))
        row = {"epoch": epoch, "lr": lr, "train_loss": loss_sum / seen, "train_acc": correct / seen,
               "val_loss": val_loss, "val_acc": val_m["accuracy"], "val_macro_f1": val_m["macro_f1"], "val_uar": val_m["uar"]}
        if model.layer_fusion:
            w = model.layer_weights().detach().cpu().numpy()
            row.update({"w{}".format(i): float(v) for i, v in enumerate(w)})
            logger.info("Layer weights: " + " ".join("{:.3f}".format(v) for v in w))
        st["history"].append(row)

        improved = val_m["macro_f1"] > st["best_f1"] or (val_m["macro_f1"] == st["best_f1"] and val_loss < st["best_loss"])
        if improved:
            st.update(best_f1=val_m["macro_f1"], best_loss=val_loss, best_epoch=epoch, bad_epochs=0)
            torch.save({"state_dict": model.state_dict(), "epoch": epoch, "val_metrics": val_m, "config": cfg.dump()},
                       os.path.join(output_dir, BEST_FILE))
            logger.info("New best (val macro F1 {:.4f}) -> {}".format(val_m["macro_f1"], BEST_FILE))
        else:
            st["bad_epochs"] += 1
        st["epoch"] = epoch
        pd.DataFrame(st["history"]).to_csv(os.path.join(output_dir, "history.csv"), index=False)

        stop = st["bad_epochs"] >= cfg.SOLVER.PATIENCE
        if not stop and epoch < cfg.SOLVER.MAX_EPOCHS and epoch % cfg.SOLVER.CHECKPOINT_PERIOD == 0:
            torch.save({**st, "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(), "rng": _rng_state()}, os.path.join(output_dir, RESUME_FILE))
        if stop:
            logger.info("Early stopping: no improvement for {} epochs".format(cfg.SOLVER.PATIENCE))
            break

    if os.path.exists(os.path.join(output_dir, RESUME_FILE)):
        os.remove(os.path.join(output_dir, RESUME_FILE))  # finished: the resume file is no longer needed
    logger.info("Training finished. Best epoch {} (val macro F1 {:.4f})".format(st["best_epoch"], st["best_f1"]))
    with open(os.path.join(output_dir, "train_summary.json"), "w") as f:
        json.dump({"best_epoch": st["best_epoch"], "best_val_macro_f1": st["best_f1"],
                   "best_val_loss": st["best_loss"], "epochs_run": st["epoch"]}, f, indent=2)
    return st


def run_test(cfg, model, loader, class_weights, output_dir, weight_path):
    """load weight_path, predict the test fold, write predictions.csv and test_metrics.json"""
    logger = logging.getLogger(LOGGER_NAME)
    state = torch.load(weight_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["state_dict"])
    model.to(cfg.MODEL.DEVICE)
    loss, m, logits, idx = evaluate(cfg, model, loader, class_weights)
    save_predictions(os.path.join(output_dir, "predictions.csv"), loader.dataset, logits, idx, cfg.DATASETS.FOLD)
    m["loss"] = loss
    m["best_epoch"] = state.get("epoch")
    with open(os.path.join(output_dir, "test_metrics.json"), "w") as f:
        json.dump(m, f, indent=2)
    logger.info("TEST fold {} ({} from epoch {}): {}".format(cfg.DATASETS.FOLD, os.path.basename(weight_path),
                                                             state.get("epoch"), format_metrics(m)))
    logger.info("Confusion matrix (rows = true {}):\n{}".format(CLASSES, np.array(m["confusion"])))
    return m
