"""Per-image utility table (phase e): run every candidate on R/V offline, store q.

One row per (image, candidate, eval variant). Per-image confusion matrices are
stored too, so global mIoU of any policy can be recomputed exactly.
For the split-half control of E1 the confusion matrix of the LEFT part of each
image (columns before `evaluation.split_column`) is stored as well; the right
part is the difference. Tables written before this addition load with the left
part missing, and the control is then reported as not available.
The table is append-only CSV + NPZ, keyed by run_id so every value is traceable.
"""
from __future__ import annotations

import csv
import json
import os
import time
import uuid
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .evaluation import confusion, per_image_q, split_column

FIELDS = ["run_id", "split", "variant", "image_id", "group", "candidate", "role", "q", "n_valid"]


class UtilityTable:
    def __init__(self, num_classes: int):
        self.num_classes = num_classes
        self.rows: List[Dict] = []
        self.cms: List[np.ndarray] = []
        self.cms_left: List[Optional[np.ndarray]] = []

    def add(self, run_id, split, variant, image_id, group, candidate, role, cm, cm_left=None):
        self.rows.append(dict(run_id=run_id, split=split, variant=variant, image_id=image_id, group=group,
                              candidate=str(candidate), role=role, q=per_image_q(cm), n_valid=int(cm.sum())))
        self.cms.append(cm.astype(np.int64))
        self.cms_left.append(None if cm_left is None else cm_left.astype(np.int64))

    # -------------------------------------------------------------- io
    def save(self, prefix: str, meta: Optional[Dict] = None):
        os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
        with open(prefix + ".csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(self.rows)
        C = self.num_classes
        zero = np.zeros((C, C), np.int64)
        has_left = np.array([c is not None for c in self.cms_left], bool)
        np.savez_compressed(prefix + "_cm.npz",
                            cms=np.stack(self.cms) if self.cms else np.zeros((0, C, C), np.int64),
                            cms_left=(np.stack([zero if c is None else c for c in self.cms_left])
                                      if self.cms else np.zeros((0, C, C), np.int64)),
                            has_left=has_left)
        with open(prefix + "_meta.json", "w") as f:
            json.dump({"num_classes": C, "n_rows": len(self.rows),
                       "n_rows_with_left_half": int(has_left.sum()), **(meta or {})}, f, indent=1)

    @classmethod
    def load(cls, prefix: str) -> "UtilityTable":
        with open(prefix + "_meta.json") as f:
            meta = json.load(f)
        t = cls(meta["num_classes"])
        with open(prefix + ".csv") as f:
            for r in csv.DictReader(f):
                r["q"] = float(r["q"]); r["n_valid"] = int(r["n_valid"])
                t.rows.append(r)
        z = np.load(prefix + "_cm.npz")
        t.cms = list(z["cms"])
        if "cms_left" in z.files:
            t.cms_left = [c if h else None for c, h in zip(z["cms_left"], z["has_left"])]
        else:                                   # table written before the split-half control existed
            t.cms_left = [None] * len(t.cms)
        assert len(t.cms) == len(t.rows) == len(t.cms_left)
        return t

    # -------------------------------------------------------------- resume helpers
    def is_complete(self, split: str, variant: str, image_ids, candidates) -> bool:
        have = {(r["image_id"], r["candidate"]) for r in self.rows if r["split"] == split and r["variant"] == variant}
        return all((i, str(c)) in have for i in image_ids for c in candidates)

    def drop(self, split: str, variant: str):
        keep = [k for k, r in enumerate(self.rows) if not (r["split"] == split and r["variant"] == variant)]
        self.rows = [self.rows[k] for k in keep]
        self.cms = [self.cms[k] for k in keep]
        self.cms_left = [self.cms_left[k] for k in keep]

    # -------------------------------------------------------------- views
    def _select(self, split: str, variant: str, roles) -> Tuple[List[int], List[str], List[str]]:
        sel = [k for k, r in enumerate(self.rows) if r["split"] == split and r["variant"] == variant and r["role"] in roles]
        imgs = sorted({self.rows[k]["image_id"] for k in sel})
        cands = sorted({self.rows[k]["candidate"] for k in sel}, key=lambda c: (c != "0", c))
        return sel, imgs, cands

    def matrix(self, split: str, variant: str, roles=("library",)) -> Tuple[List[str], List[str], List[str], np.ndarray, np.ndarray]:
        """Return image_ids, groups, candidates, Q[n_img, n_cand], CM[n_img, n_cand, C, C]."""
        sel, imgs, cands = self._select(split, variant, roles)
        ii = {k: i for i, k in enumerate(imgs)}
        cc = {k: i for i, k in enumerate(cands)}
        Q = np.full((len(imgs), len(cands)), np.nan)
        CM = np.zeros((len(imgs), len(cands), self.num_classes, self.num_classes), np.int64)
        groups = [""] * len(imgs)
        filled = np.zeros((len(imgs), len(cands)), bool)
        for k in sel:
            r = self.rows[k]
            i, j = ii[r["image_id"]], cc[r["candidate"]]
            Q[i, j] = r["q"]; CM[i, j] = self.cms[k]; groups[i] = r["group"]; filled[i, j] = True
        if not filled.all():
            missing = int((~filled).sum())
            raise ValueError(f"utility table incomplete for {split}/{variant}: {missing} missing (image, candidate) cells")
        if np.isnan(Q).any():
            raise ValueError(f"utility table for {split}/{variant}: {int(np.isnan(Q).sum())} cells have no valid pixel (q undefined)")
        return imgs, groups, cands, Q, CM

    def matrix_left(self, split: str, variant: str, roles=("library",)) -> Optional[np.ndarray]:
        """Left-part confusion matrices aligned with `matrix()` ([n_img, n_cand, C, C]);
        None when at least one selected row was collected without them."""
        sel, imgs, cands = self._select(split, variant, roles)
        if not sel or any(self.cms_left[k] is None for k in sel):
            return None
        ii = {k: i for i, k in enumerate(imgs)}
        cc = {k: i for i, k in enumerate(cands)}
        CML = np.zeros((len(imgs), len(cands), self.num_classes, self.num_classes), np.int64)
        for k in sel:
            r = self.rows[k]
            CML[ii[r["image_id"]], cc[r["candidate"]]] = self.cms_left[k]
        return CML


def collect(
    table: UtilityTable,
    images: Iterable[Tuple[str, str, np.ndarray, np.ndarray]],
    candidates: Sequence[Tuple[str, str]],
    predict: Callable[[str, np.ndarray], np.ndarray],
    split: str,
    variant: str,
    run_id: Optional[str] = None,
) -> str:
    """images: iterable of (image_id, group, img HxWx3 uint8, label HxW in [0,C) or 255).
    candidates: [(candidate_id, role)], role in {'library','baseline','replica','mixture'}; '0' is the no-op.
    predict(candidate_id, img) -> HxW int prediction in [0, C).
    """
    run_id = run_id or f"util-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
    C = table.num_classes
    for image_id, group, img, lab in images:
        col = split_column(lab)
        for cid, role in candidates:
            pred = predict(cid, img)
            table.add(run_id, split, variant, image_id, group, cid, role, confusion(pred, lab, C),
                      confusion(pred[:, :col], lab[:, :col], C))
    return run_id
