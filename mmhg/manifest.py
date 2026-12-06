"""Source-only split manifests for MMHG (phase b).

Builds T/R/V (~70/15/15) from the Cityscapes *train* split, grouping by city
(which also groups sequences), checks class coverage of the 7 CS-7 classes, and
draws a fixed probe set P from T. Every list is hashed; the manifest itself is
hashed and written once ("frozen"): re-running refuses to overwrite unless
--force is given.

Only Cityscapes train images are listed. Target datasets are never read here.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

CS7_TRAIN_IDS = [0, 1, 2, 8, 10, 11, 13]  # trainIds kept by S²-Corr (register_cityscapes_seen7.py)
CS7_NAMES = ["road", "sidewalk", "building", "vegetation", "sky", "person", "car"]
# Cityscapes trainId -> class name (standard 19-class order, as datasets/cityscapes_19.json in S²-Corr)
CS19_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
              "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]
assert [CS19_NAMES[i] for i in CS7_TRAIN_IDS] == CS7_NAMES
MANIFEST_VERSION = 1


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def list_hash(ids: Sequence[str]) -> str:
    """Order-independent hash of a list of image ids."""
    return sha256_text("\n".join(sorted(ids)))


def city_of(image_id: str) -> str:
    # image ids follow S²-Corr: "<city>/<city>_<seq>_<frame>"
    return image_id.split("/")[0]


def sequence_of(image_id: str) -> str:
    stem = image_id.split("/")[-1]
    m = re.match(r"(.+?)_(\d+)_(\d+)$", stem)
    return f"{m.group(1)}_{m.group(2)}" if m else stem


def scan_cityscapes_train(root: str) -> List[Dict]:
    """Return [{'id','image','label'}] for Cityscapes train (labelTrainIds, 19-class)."""
    root = Path(root)
    img_root = root / "leftImg8bit" / "train"
    gt_root = None
    for cand in ("gtFine_19/train", "gtFine/train"):
        if (root / cand).exists():
            gt_root = root / cand
            break
    if not img_root.exists() or gt_root is None:
        raise FileNotFoundError(f"Cityscapes train not found under {root} (need leftImg8bit/train and gtFine*/train)")
    items = []
    for img in sorted(img_root.rglob("*_leftImg8bit.png")):
        city = img.parent.name
        stem = img.name.replace("_leftImg8bit.png", "")
        gt = gt_root / city / f"{stem}_gtFine_labelTrainIds.png"
        if gt.exists():
            items.append({"id": f"{city}/{stem}", "image": str(img), "label": str(gt)})
    return items


def class_presence(label_path: str, min_pixels: int = 64) -> List[int]:
    from PIL import Image

    m = np.array(Image.open(label_path), dtype=np.uint8)
    return [int((m == c).sum() >= min_pixels) for c in CS7_TRAIN_IDS]


def _coverage(ids: Sequence[str], presence: Dict[str, List[int]]) -> Dict[str, float]:
    if not ids or not presence:
        return {}
    arr = np.array([presence[i] for i in ids], dtype=float)
    return {n: float(v) for n, v in zip(CS7_NAMES, arr.mean(0))}


def split_by_city(
    ids: Sequence[str],
    presence: Optional[Dict[str, List[int]]],
    fractions=(0.70, 0.15, 0.15),
    seed: int = 0,
    trials: int = 5000,
    min_class_frac: float = 0.02,
) -> Dict[str, List[str]]:
    """Seeded search over city assignments: R and V get whole cities, T the rest.

    Score = deviation of R/V sizes from target + penalty when a CS-7 class is
    present in < min_class_frac of images of a split (needs `presence`).
    """
    by_city = defaultdict(list)
    for i in ids:
        by_city[city_of(i)].append(i)
    cities = sorted(by_city)
    if len(cities) < 3:
        raise ValueError("need at least 3 cities to split by city")
    n = len(ids)
    tgt_r, tgt_v = fractions[1] * n, fractions[2] * n
    rng = random.Random(seed)
    best, best_score = None, float("inf")
    for _ in range(trials):
        order = cities[:]
        rng.shuffle(order)
        r, v, t = [], [], []
        nr = nv = 0
        for c in order:
            k = len(by_city[c])
            if nr < tgt_r and abs(nr + k - tgt_r) <= abs(nr - tgt_r) + 1e-9:
                r.append(c); nr += k
            elif nv < tgt_v and abs(nv + k - tgt_v) <= abs(nv - tgt_v) + 1e-9:
                v.append(c); nv += k
            else:
                t.append(c)
        if not r or not v or not t:
            continue
        score = abs(nr - tgt_r) / n + abs(nv - tgt_v) / n
        if presence:
            for group in (r, v, t):
                gids = [i for c in group for i in by_city[c]]
                cov = _coverage(gids, presence)
                score += sum(max(0.0, min_class_frac - x) for x in cov.values()) * 10
        if score < best_score:
            best_score, best = score, (sorted(t), sorted(r), sorted(v))
    t, r, v = best
    return {
        "T": sorted(i for c in t for i in by_city[c]),
        "R": sorted(i for c in r for i in by_city[c]),
        "V": sorted(i for c in v for i in by_city[c]),
        "_cities": {"T": t, "R": r, "V": v},
        "_score": best_score,
    }


def draw_probes(t_ids: Sequence[str], k: int = 64, seed: int = 0) -> List[str]:
    """Round-robin over T's cities so P covers them evenly; deterministic order."""
    rng = random.Random(seed + 1009)
    by_city = defaultdict(list)
    for i in sorted(t_ids):
        by_city[city_of(i)].append(i)
    for c in by_city:
        rng.shuffle(by_city[c])
    out, cities = [], sorted(by_city)
    while len(out) < k and any(by_city.values()):
        for c in cities:
            if by_city[c] and len(out) < k:
                out.append(by_city[c].pop())
    return out  # order matters: it is the probe order used for signatures


def build_manifest(
    items: List[Dict],
    seed: int = 0,
    n_probes: int = 64,
    hash_files: bool = False,
    use_presence: bool = True,
    source_root: str = "",
) -> Dict:
    ids = [it["id"] for it in items]
    presence = None
    if use_presence:
        presence = {it["id"]: class_presence(it["label"]) for it in items}
    sp = split_by_city(ids, presence, seed=seed)
    probes = draw_probes(sp["T"], n_probes, seed)
    m = {
        "version": MANIFEST_VERSION,
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "cityscapes_train_cs7",
        "source_root": source_root,
        "seed": seed,
        "classes": CS7_NAMES,
        "class_train_ids": CS7_TRAIN_IDS,
        "splits": {"T": sp["T"], "R": sp["R"], "V": sp["V"], "P": probes},
        "cities": sp["_cities"],
        "counts": {k: len(v) for k, v in {"T": sp["T"], "R": sp["R"], "V": sp["V"], "P": probes}.items()},
        "list_hashes": {k: list_hash(v) for k, v in {"T": sp["T"], "R": sp["R"], "V": sp["V"]}.items()},
        "probe_order_hash": sha256_text("\n".join(probes)),
        "class_coverage": {k: _coverage(sp[k], presence) for k in ("T", "R", "V")} if presence else None,
        "split_search_score": sp["_score"],
    }
    if hash_files:
        path_of = {it["id"]: it for it in items}
        m["probe_file_hashes"] = {i: sha256_file(path_of[i]["image"]) for i in probes}
    m["manifest_hash"] = manifest_hash(m)
    check_manifest(m)
    return m


def manifest_hash(m: Dict) -> str:
    body = {k: v for k, v in m.items() if k not in ("manifest_hash", "created_utc")}
    return sha256_text(json.dumps(body, sort_keys=True))


def check_manifest(m: Dict) -> None:
    """Raise if splits overlap, share a city, P not in T, or hash mismatch."""
    s = {k: set(v) for k, v in m["splits"].items()}
    for a, b in (("T", "R"), ("T", "V"), ("R", "V")):
        inter = s[a] & s[b]
        if inter:
            raise AssertionError(f"splits {a} and {b} overlap on {len(inter)} images")
        ca = {city_of(i) for i in s[a]}
        cb = {city_of(i) for i in s[b]}
        if ca & cb:
            raise AssertionError(f"splits {a} and {b} share cities {sorted(ca & cb)}")
    if not s["P"] <= s["T"]:
        raise AssertionError("probe set P must be a subset of T")
    if len(m["splits"]["P"]) != len(s["P"]):
        raise AssertionError("duplicate probes")
    for k in ("T", "R", "V"):
        if list_hash(m["splits"][k]) != m["list_hashes"][k]:
            raise AssertionError(f"list hash mismatch for {k}")
    if "manifest_hash" in m and manifest_hash(m) != m["manifest_hash"]:
        raise AssertionError("manifest hash mismatch: file was edited after freezing")


def write_frozen(m: Dict, path: str, force: bool = False) -> None:
    if os.path.exists(path) and not force:
        raise FileExistsError(f"{path} exists; manifests are frozen. Use --force only before any target is observed.")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(m, f, indent=1)


def load_manifest(path: str) -> Dict:
    with open(path) as f:
        m = json.load(f)
    check_manifest(m)
    return m


# ------------------------------------------------------------------ verification set (preregistration of 2026-12-06)
def scan_cityscapes_val_ids(root: str) -> List[str]:
    """Ids of Cityscapes val ("<city>/<city>_<seq>_<frame>") from FILE NAMES only: no image or label is opened.
    Only images with a 19-class label file are listed."""
    root = Path(root)
    img_root = root / "leftImg8bit" / "val"
    gt_root = next((root / c for c in ("gtFine_19/val", "gtFine/val") if (root / c).exists()), None)
    if not img_root.exists() or gt_root is None:
        raise FileNotFoundError(f"Cityscapes val not found under {root} (need leftImg8bit/val and gtFine/val)")
    ids = []
    for img in sorted(img_root.rglob("*_leftImg8bit.png")):
        stem = img.name.replace("_leftImg8bit.png", "")
        if (gt_root / img.parent.name / f"{stem}_gtFine_labelTrainIds.png").exists():
            ids.append(f"{img.parent.name}/{stem}")
    return ids


def verification_record(ids: Sequence[str], train_cities: Sequence[str]) -> Dict:
    """Frozen list of the verification images, opened once at the end of development."""
    cities = sorted({city_of(i) for i in ids})
    clash = sorted(set(cities) & set(train_cities))
    if clash:
        raise AssertionError(f"verification cities also in T/R/V: {clash}")
    body = {"source": "cityscapes_val", "n": len(ids), "cities": cities, "ids": sorted(ids),
            "n_sequences": len({sequence_of(i) for i in ids}),
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    body["hash"] = list_hash(ids)
    return body
