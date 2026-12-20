import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from data.labels import CLASSES

LABELS = list(range(len(CLASSES)))


def compute_metrics(y_true, y_pred, sex=None):
    """accuracy, macro F1, UAR (= balanced accuracy = mean per-class recall), per-class recall / F1,
    confusion matrix (rows = true class), and the same headline metrics per sex if `sex` is given"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rec = recall_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "uar": float(rec.mean()),
        "recall": {c: float(r) for c, r in zip(CLASSES, rec)},
        "f1": {c: float(v) for c, v in zip(CLASSES, f1)},
        "confusion": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
    }
    if sex is not None:
        sex = np.asarray(sex)
        out["by_sex"] = {}
        for s in sorted(set(sex)):
            m = sex == s
            out["by_sex"][s] = {
                "n": int(m.sum()),
                "accuracy": float(accuracy_score(y_true[m], y_pred[m])),
                "macro_f1": float(f1_score(y_true[m], y_pred[m], labels=LABELS, average="macro", zero_division=0)),
            }
    return out


def format_metrics(m):
    s = "acc {:.3f} | macro F1 {:.3f} | UAR {:.3f} | recall ".format(m["accuracy"], m["macro_f1"], m["uar"])
    s += " ".join("{}={:.2f}".format(c, m["recall"][c]) for c in CLASSES)
    if "by_sex" in m:
        s += " | F1 by sex " + " ".join("{}={:.3f} (n={})".format(k, v["macro_f1"], v["n"]) for k, v in m["by_sex"].items())
    return s
