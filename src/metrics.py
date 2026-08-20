from __future__ import annotations
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def expected_calibration_error(probs, labels, n_bins=15):
    probs = np.asarray(probs)
    labels = np.asarray(labels)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == labels).astype(np.float32)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def classification_metrics(logits, labels):
    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
    y = labels.detach().cpu().numpy()
    pred = probs.argmax(axis=1)

    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "ece": expected_calibration_error(probs, y),
    }
    try:
        metrics["auroc"] = float(
            roc_auc_score(y, probs, multi_class="ovr", average="macro")
        )
    except ValueError:
        metrics["auroc"] = float("nan")
    return metrics
