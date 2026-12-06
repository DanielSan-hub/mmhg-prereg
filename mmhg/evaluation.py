"""Metrics: per-image q, confusion-based mIoU, seen/unseen, paired group bootstrap."""
from __future__ import annotations

from typing import Callable, Dict, Optional, Sequence

import numpy as np


def confusion(pred: np.ndarray, gt: np.ndarray, num_classes: int, ignore: int = 255) -> np.ndarray:
    """Confusion matrix [gt, pred] over valid pixels."""
    valid = gt != ignore
    g = gt[valid].astype(np.int64)
    p = pred[valid].astype(np.int64)
    if (p >= num_classes).any() or (g >= num_classes).any():
        raise ValueError("label or prediction outside [0, num_classes)")
    return np.bincount(g * num_classes + p, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def iou_from_conf(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(float)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, tp / union, np.nan)


def per_image_q(cm: np.ndarray) -> float:
    """Mean IoU over classes with non-empty union in this image.

    A class predicted but absent from the GT has union > 0 and IoU 0, so false
    predictions of absent classes are penalised (plan §7, E1).
    Returns NaN when the image has no valid pixel.
    """
    iou = iou_from_conf(cm)
    return float(np.nanmean(iou)) if np.isfinite(iou).any() else float("nan")


def miou(cm: np.ndarray, classes: Optional[Sequence[int]] = None) -> float:
    iou = iou_from_conf(cm)
    if classes is not None:
        iou = iou[list(classes)]
    return float(np.nanmean(iou))


def seen_unseen(cm: np.ndarray, seen: Sequence[int]) -> Dict[str, float]:
    n = cm.shape[0]
    unseen = [c for c in range(n) if c not in set(seen)]
    s, u = miou(cm, seen), miou(cm, unseen) if unseen else float("nan")
    hm = 2 * s * u / (s + u) if unseen and (s + u) > 0 else float("nan")
    return {"miou": miou(cm), "seen": s, "unseen": u, "hmean": hm}


def paired_group_bootstrap(
    values_a: np.ndarray,
    values_b: np.ndarray,
    groups: Sequence[str],
    n_boot: int = 2000,
    seed: int = 0,
    stat: Callable[[np.ndarray], float] = np.nanmean,
) -> Dict[str, float]:
    """CI of stat(a) - stat(b), resampling whole groups (city / sequence).

    Pixels are never treated as independent samples; images inside a group are
    resampled together.
    """
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    groups = np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        sel = np.concatenate([idx[g] for g in pick])
        diffs.append(stat(a[sel]) - stat(b[sel]))
    diffs = np.array(diffs)
    return {"delta": float(stat(a) - stat(b)), "lo": float(np.percentile(diffs, 2.5)),
            "hi": float(np.percentile(diffs, 97.5)), "n_groups": int(len(ug)), "n_boot": n_boot}


# --------------------------------------------------------------------------- helpers for the E1 controls
def split_column(lab: np.ndarray, ignore: int = 255) -> int:
    """Column c such that [0, c) and [c, W) hold (almost) the same number of valid pixels.

    Used by the split-half control of E1: the candidate is chosen on one part of
    the image and scored on the other. Depends on the label mask only, so it is
    the same for every candidate. Falls back to W // 2 when nothing is valid.
    """
    per_col = (lab != ignore).sum(0)
    total = int(per_col.sum())
    w = int(lab.shape[1])
    if total == 0 or w < 2:
        return max(1, w // 2)
    c = int(np.searchsorted(np.cumsum(per_col), total / 2.0)) + 1
    return int(min(max(c, 1), w - 1))


def q_matrix(CM: np.ndarray) -> np.ndarray:
    """`per_image_q` for a stack of confusion matrices [..., C, C] (NaN where no pixel is valid)."""
    CM = np.asarray(CM, dtype=np.float64)
    tp = np.diagonal(CM, axis1=-2, axis2=-1)
    union = CM.sum(-1) + CM.sum(-2) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / np.where(union > 0, union, 1.0), np.nan)
    ok = np.isfinite(iou)
    n = ok.sum(-1)
    s = np.where(ok, iou, 0.0).sum(-1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def group_bootstrap_mean(values: np.ndarray, groups: Sequence[str], n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """CI of the mean of per-image values, resampling whole groups. Keys: mean, lo, hi, n_groups."""
    v = np.asarray(values, float)
    r = paired_group_bootstrap(v, np.zeros_like(v), groups, n_boot=n_boot, seed=seed)
    return {"mean": r["delta"], "lo": r["lo"], "hi": r["hi"], "n_groups": r["n_groups"], "n_boot": n_boot}


def conf_group_bootstrap(CM_a: np.ndarray, CM_b: np.ndarray, groups: Sequence[str],
                         fn: Callable[[np.ndarray], float], n_boot: int = 2000, seed: int = 0) -> Dict[str, float]:
    """CI of fn(sum CM_a) - fn(sum CM_b) for statistics of the pooled confusion matrix (e.g. mIoU),
    resampling whole groups. CM_*: [n_images, C, C]."""
    groups = np.asarray(groups)
    ug, inv = np.unique(groups, return_inverse=True)
    C = CM_a.shape[-1]
    ga = np.zeros((len(ug), C, C)); gb = np.zeros((len(ug), C, C))
    np.add.at(ga, inv, CM_a); np.add.at(gb, inv, CM_b)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for k in range(n_boot):
        w = np.bincount(rng.integers(0, len(ug), size=len(ug)), minlength=len(ug)).astype(float)
        diffs[k] = fn(np.tensordot(w, ga, 1)) - fn(np.tensordot(w, gb, 1))
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))) if len(diffs) else (float("nan"),) * 2
    return {"delta": float(fn(CM_a.sum(0)) - fn(CM_b.sum(0))), "lo": lo, "hi": hi, "n_groups": int(len(ug)), "n_boot": n_boot}


def _ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (ties share the mean rank)."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(len(x), dtype=float)
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + j) / 2.0
        i = j + 1
    return r


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return pearson(_ranks(x[ok]), _ranks(y[ok])) if ok.sum() >= 3 else float("nan")
