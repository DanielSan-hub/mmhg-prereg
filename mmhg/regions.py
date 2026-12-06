"""Class pairs and image regions of the readout (preregistration of 2026-12-06, section 3.2).

For a class c and its competitor k (the class the base confuses most often with c on T):
  * interior   = pixels of c farther than `width` px from the contour of c (mask of c eroded by 8 px);
  * boundary   = band across the contour of c: `width` px inside and `width` px outside;
  * background = pixels annotated as k beyond the boundary band ("sfondo verificato").
Distances are Euclidean (scipy distance_transform_edt) on the full-resolution 7-class label map;
ignore pixels (255) never belong to a region. A region is used only if it has at least
`min_px` pixels (256), otherwise it is empty and its readouts are NaN.

The three regions are disjoint, so the global readout (mean over the union of the valid regions)
is the pixel-weighted mean of the regional ones, for E and for J alike.
The random partition control splits the same union into groups of the same sizes, at random,
with a seed fixed by the image id and the pair.
"""
from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

REGIONS = ("interior", "boundary", "background")
WIDTH = 8
MIN_PX = 256
IGNORE = 255


def competitor_pairs(cm: np.ndarray) -> List[Tuple[int, int]]:
    """[(c, k)] with k = argmax_{k != c} cm[c, k]: the class most often predicted when the truth is c.
    cm: confusion matrix [truth, prediction] of the base on T. Classes absent from T get no pair."""
    cm = np.asarray(cm, dtype=np.float64)
    out = []
    for c in range(cm.shape[0]):
        row = cm[c].copy()
        if row.sum() <= 0:
            continue
        row[c] = -1.0
        out.append((c, int(np.argmax(row))))
    return out


def pair_regions(lab: np.ndarray, c: int, k: int, width: int = WIDTH, min_px: int = MIN_PX,
                 ignore: int = IGNORE) -> Dict[str, np.ndarray]:
    """Boolean HxW masks {interior, boundary, background}; a region under `min_px` pixels is all False."""
    from scipy.ndimage import distance_transform_edt

    lab = np.asarray(lab)
    valid = lab != ignore
    mask_c = lab == c
    empty = np.zeros(lab.shape, bool)
    if not mask_c.any():
        return {r: empty.copy() for r in REGIONS}
    d_in = distance_transform_edt(mask_c)          # c pixels: distance to the nearest non-c pixel
    d_out = distance_transform_edt(~mask_c)        # non-c pixels: distance to the nearest c pixel
    regs = {
        "interior": mask_c & (d_in > width),
        "boundary": ((mask_c & (d_in <= width)) | (~mask_c & (d_out <= width))) & valid,
        "background": (lab == k) & (d_out > width),
    }
    return {r: (m if int(m.sum()) >= min_px else empty.copy()) for r, m in regs.items()}


def random_partition(regs: Dict[str, np.ndarray], seed_key: str) -> Dict[str, np.ndarray]:
    """Same pixels as the union of the valid regions, split at random into groups of the same sizes."""
    sizes = {r: int(regs[r].sum()) for r in REGIONS}
    union = np.zeros_like(next(iter(regs.values())), dtype=bool)
    for r in REGIONS:
        union |= regs[r]
    idx = np.flatnonzero(union.ravel())
    rng = np.random.default_rng(int(hashlib.sha256(seed_key.encode()).hexdigest()[:15], 16))
    perm = idx[rng.permutation(len(idx))]
    out, start = {}, 0
    for r in REGIONS:
        m = np.zeros(union.size, bool)
        m[perm[start:start + sizes[r]]] = True
        start += sizes[r]
        out[r] = m.reshape(union.shape)
    return out


def mask_hash(m: np.ndarray) -> str:
    return hashlib.sha256(np.packbits(np.asarray(m, bool).ravel()).tobytes()).hexdigest()


def probe_regions(lab: np.ndarray, pairs: Sequence[Tuple[int, int]], image_id: str, width: int = WIDTH,
                  min_px: int = MIN_PX, with_random: bool = True) -> Dict:
    """All regions of one image: {'regions': {c: {r: mask}}, 'random': {c: {r: mask}}, 'meta': {...}}."""
    regions, rand, meta = {}, {}, {}
    for c, k in pairs:
        regs = pair_regions(lab, c, k, width, min_px)
        regions[c] = regs
        meta[str(c)] = {"k": int(k), **{r: {"n_px": int(regs[r].sum()), "sha256": mask_hash(regs[r])} for r in REGIONS}}
        if with_random:
            rand[c] = random_partition(regs, f"{image_id}|{c}|{k}")
    return {"regions": regions, "random": rand, "meta": meta}


def regions_record(per_image: Dict[str, Dict], pairs: Sequence[Tuple[int, int]], width: int, min_px: int,
                   label_hashes: Dict[str, str]) -> Dict:
    """Frozen description of the regions of a set of images (counts and mask hashes), with its own hash."""
    body = {"pairs": [[int(c), int(k)] for c, k in pairs], "width": width, "min_px": min_px,
            "regions": list(REGIONS), "images": per_image, "label_sha256": label_hashes}
    body["hash"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def check_regions(record: Dict, image_id: str, meta_now: Dict) -> Optional[str]:
    """None if the regions recomputed now match the frozen record, else a message."""
    frozen = record["images"].get(image_id)
    if frozen is None:
        return f"{image_id}: not in the frozen region record"
    for c, d in frozen.items():
        now = meta_now.get(c)
        if now is None or now["k"] != d["k"]:
            return f"{image_id}: pair of class {c} differs from the frozen record"
        for r in REGIONS:
            if now[r]["sha256"] != d[r]["sha256"]:
                return f"{image_id}: region {r} of class {c} differs from the frozen record"
    return None


def overlay(img: np.ndarray, regs: Dict[str, np.ndarray], alpha: float = 0.55) -> np.ndarray:
    """RGB preview for the visual check: interior green, boundary yellow, background red."""
    colours = {"interior": (40, 200, 60), "boundary": (250, 220, 30), "background": (230, 40, 40)}
    out = img.astype(np.float32).copy()
    for r, col in colours.items():
        m = regs[r]
        out[m] = out[m] * (1 - alpha) + np.array(col, np.float32) * alpha
    return np.clip(out, 0, 255).astype(np.uint8)
