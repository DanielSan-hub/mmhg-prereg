"""mIoU, per-class score offsets and bootstrap for the per-domain correction study (numpy only).

Confusion matrices are [gt, pred]. mIoU follows detectron2's SemSegEvaluator, which produced S²-Corr's numbers:
the mean IoU over the classes that have ground-truth pixels in the evaluated set.

Per-class offsets b (one per class) are added to the logits s_c = log(p_c / (1 - p_c)) of the official output;
the prediction is argmax_c (s_c + b_c). They are fitted by coordinate ascent of the mean mIoU over the given
domains, on weighted sampled pixels: in every image up to k pixels per ground-truth class, each with weight
(pixels of that class in the image) / (sampled pixels of that class), so the weighted confusion matrix is an
unbiased estimate of the full one. For one class c and every value t on the grid, the confusion matrix is computed
exactly with one pass over the pixels: pixel i goes to c iff t > d_i = max_{k != c}(s_k + b_k) - s_c, and
otherwise stays with a_i = argmax_{k != c}(s_k + b_k).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PTS = 100.0


# ------------------------------------------------------------------ metrics
def iou_vec(cm: np.ndarray) -> np.ndarray:
    """IoU per class (NaN for classes without ground-truth pixels). cm [..., C, C] = [gt, pred]."""
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    gt = cm.sum(-1)
    pred = cm.sum(-2)
    union = gt + pred - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((gt > 0) & (union > 0), tp / np.where(union > 0, union, 1.0), np.nan)


def miou(cm: np.ndarray) -> np.ndarray:
    """detectron2 mIoU (mean over classes with ground truth), in points. Works on stacks [..., C, C]."""
    iou = iou_vec(cm)
    ok = np.isfinite(iou)
    n = ok.sum(-1)
    s = np.where(ok, iou, 0.0).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, s / np.maximum(n, 1), np.nan) * PTS


def weighted_conf(y: np.ndarray, pred: np.ndarray, w: np.ndarray, C: int) -> np.ndarray:
    return np.bincount(y.astype(np.int64) * C + pred.astype(np.int64), weights=w, minlength=C * C).reshape(C, C)


def per_image_conf(img: np.ndarray, y: np.ndarray, pred: np.ndarray, w: np.ndarray, n_img: int, C: int) -> np.ndarray:
    """Weighted confusion matrix of every image [n_img, C, C] from sampled pixels (img = image index of each pixel)."""
    idx = (img.astype(np.int64) * C + y.astype(np.int64)) * C + pred.astype(np.int64)
    return np.bincount(idx, weights=w, minlength=n_img * C * C).reshape(n_img, C, C)


# ------------------------------------------------------------------ offsets
def tie_break(C: int) -> np.ndarray:
    """Tiny decreasing epsilon so that argmax ties (scores stored in float16) go to the lower index, as np.argmax."""
    return -np.arange(C, dtype=np.float64) * 1e-7


def prepare_scores(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=np.float64)
    return S + tie_break(S.shape[1])


def predict(S64: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.argmax(S64 + b, axis=1)


def _class_curve(S64: np.ndarray, y: np.ndarray, w: np.ndarray, b: np.ndarray, c: int, grid: np.ndarray,
                 gt: np.ndarray) -> np.ndarray:
    """mIoU (points) of one domain for b_c = each grid value, the other offsets fixed."""
    n, C = S64.shape
    Z = S64 + b
    Z[:, c] = -np.inf
    a = np.argmax(Z, axis=1)
    m = Z[np.arange(n), a]
    d = m - S64[:, c]
    G = len(grid)
    # pixel i is predicted c for grid index j >= J_i (t_j > d_i)
    J = np.searchsorted(grid, d, side="right")
    yc = (y == c)
    ya = (y == a)
    W = np.cumsum(np.bincount(J, weights=w, minlength=G + 1)[:G])
    Wc = np.cumsum(np.bincount(J, weights=w * yc, minlength=G + 1)[:G])
    A = np.cumsum(np.bincount(J * C + a, weights=w, minlength=(G + 1) * C).reshape(G + 1, C)[:G], axis=0)
    B = np.cumsum(np.bincount(J * C + a, weights=w * ya, minlength=(G + 1) * C).reshape(G + 1, C)[:G], axis=0)
    pred0 = np.bincount(a, weights=w, minlength=C)
    tp0 = np.bincount(a, weights=w * ya, minlength=C)
    pred = pred0[None, :] - A
    tp = tp0[None, :] - B
    pred[:, c] = W
    tp[:, c] = Wc
    union = gt[None, :] + pred - tp
    valid = gt > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / np.where(union > 0, union, 1.0), 0.0)
    return iou[:, valid].mean(1) * PTS


def objective(data: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], b: np.ndarray, C: int) -> float:
    return float(np.mean([miou(weighted_conf(y, predict(S, b), w, C)) for S, y, w in data]))


def fit_offsets(data: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]], grid: np.ndarray,
                sweeps: int = 6, b0: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[float]]:
    """Offsets maximising the MEAN over `data` (one entry per domain: S64 [n, C] from prepare_scores, y, w) of the
    weighted mIoU. Coordinate ascent over classes on `grid` (which contains 0); a value changes only when it gains
    more than 1e-9 points. Returns (b, objective after each sweep, starting with b0)."""
    C = data[0][0].shape[1]
    grid = np.asarray(grid, np.float64)
    b = np.zeros(C) if b0 is None else np.asarray(b0, np.float64).copy()
    gts = [np.bincount(y, weights=w, minlength=C) for _, y, w in data]
    if b0 is not None and not np.all(np.isin(b, grid)):
        raise ValueError("starting offsets must lie on the grid")
    trace = [objective(data, b, C)]
    for _ in range(sweeps):
        for c in range(C):
            curve = np.mean([_class_curve(S, y, w, b, c, grid, g) for (S, y, w), g in zip(data, gts)], axis=0)
            cur = curve[int(np.searchsorted(grid, b[c]))]        # the current value is on the grid
            j = int(np.argmax(curve))
            if curve[j] > cur + 1e-9:
                b[c] = grid[j]
        trace.append(objective(data, b, C))
        if trace[-1] <= trace[-2] + 1e-9:
            break
    return b, trace


def offset_grid(spec: Sequence[float]) -> np.ndarray:
    lo, hi, step = (float(x) for x in spec)
    g = np.round(np.arange(lo, hi + step / 2, step), 6)
    if not np.any(g == 0):
        g = np.sort(np.append(g, 0.0))
    return g


# ------------------------------------------------------------------ bootstrap
def group_sums(conf: np.ndarray, groups: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Sum the per-image confusion matrices [n, C, C] inside each group -> ([G, C, C], group names)."""
    g = np.asarray(groups)
    names, inv = np.unique(g, return_inverse=True)
    out = np.zeros((len(names),) + conf.shape[1:])
    np.add.at(out, inv, conf)
    return out, names


def boot_weights(n_groups: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Multinomial resampling of groups: [n_boot, n_groups] counts."""
    return np.stack([np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups) for _ in range(n_boot)]).astype(float)


def boot_delta(conf_a: np.ndarray, conf_b: np.ndarray, groups: Sequence[str], n_boot: int,
               rng: np.random.Generator) -> np.ndarray:
    """Bootstrap draws of miou(sum conf_a) - miou(sum conf_b), resampling whole groups. conf_*: [n, C, C]."""
    ga, _ = group_sums(conf_a, groups)
    gb, _ = group_sums(conf_b, groups)
    W = boot_weights(len(ga), n_boot, rng)
    return miou(np.tensordot(W, ga, 1)) - miou(np.tensordot(W, gb, 1))


def ci95(draws: np.ndarray) -> Tuple[float, float]:
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


# ------------------------------------------------------------------ per-image choice (split-half control)
def q_matrix(CM: np.ndarray) -> np.ndarray:
    """Per-image q of the preregistration (mean IoU over classes with non-empty union), [..., C, C] -> [...]."""
    CM = np.asarray(CM, dtype=np.float64)
    tp = np.diagonal(CM, axis1=-2, axis2=-1)
    union = CM.sum(-1) + CM.sum(-2) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(union > 0, tp / np.where(union > 0, union, 1.0), np.nan)
    ok = np.isfinite(iou)
    n = ok.sum(-1)
    s = np.where(ok, iou, 0.0).sum(-1)
    return np.where(n > 0, s / np.maximum(n, 1), np.nan)


def per_image_choice(CM: np.ndarray, CML: np.ndarray, groups: Sequence[str], n_boot: int,
                     rng: np.random.Generator) -> Dict:
    """Per-image oracle over the configurations vs the best single configuration of the domain, with the
    split-half control of the preregistration (choose on the left part of each image, score on the right one and
    vice versa). CM, CML: [n_img, n_cfg, C, C] (whole image, left part)."""
    Q = q_matrix(CM)
    QL, QR = q_matrix(CML), q_matrix(CM - CML)
    ok = np.isfinite(QL).all(1) & np.isfinite(QR).all(1) & np.isfinite(Q).all(1)
    Q, QL, QR = Q[ok], QL[ok], QR[ok]
    g = np.asarray(groups)[ok]
    n = len(Q)
    if n < 2:
        return {"available": False}
    r = np.arange(n)
    margin = (Q.max(1).mean() - Q.mean(0).max()) * PTS
    jL, jR = QL.argmax(1), QR.argmax(1)
    bL, bR = int(QL.mean(0).argmax()), int(QR.mean(0).argmax())
    within = 0.5 * ((QL[r, jL] - QL[:, bL]) + (QR[r, jR] - QR[:, bR])) * PTS
    transfer = 0.5 * ((QR[r, jL] - QR[:, bR]) + (QL[r, jR] - QL[:, bL])) * PTS
    names, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=transfer, minlength=len(names))
    cnts = np.bincount(inv, minlength=len(names)).astype(float)
    W = boot_weights(len(names), n_boot, rng)
    draws = (W @ sums) / np.maximum(W @ cnts, 1)
    lo, hi = ci95(draws)
    agree = float((jL == jR).mean())
    pL = np.bincount(jL, minlength=Q.shape[1]) / n
    pR = np.bincount(jR, minlength=Q.shape[1]) / n
    chance = float((pL * pR).sum())
    return {"available": True, "n_images": int(n), "oracle_margin": float(margin),
            "within": float(within.mean()), "transfer": float(transfer.mean()), "transfer_ci": [lo, hi],
            "agreement": agree, "agreement_chance": chance}
