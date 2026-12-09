"""Target domains of the OVDG-SS benchmark (Dv-19) for the per-domain correction study.

Finds ACDC, BDD100K and Mapillary Vistas in the folder where the person put the downloads (zip files as
downloaded, or folders already extracted), extracts ONLY the parts the benchmark uses, converts Mapillary to the 19
Cityscapes trainIds exactly as S²-Corr does (tools/convert_datasets_to19/mapillary.py), and freezes a manifest
with the two halves of every domain BEFORE any measurement.

  ACDC-19   ACDC train, 1600 images (400 fog/night/rain/snow), gt *_gt_labelTrainIds.png    (register_acdc.py)
  BDD-19    BDD100K 10k val, 1000 images, labels/sem_seg/masks/val (trainIds)              (register_bdd.py)
  Mapi-19   Mapillary Vistas validation, 2000 images, v1.2 labels -> trainIds               (register_mapi.py)

Halves: random but grouped, so that near-identical images never sit on both sides: ACDC by blocks of consecutive
frames of the same recording (inside each condition), BDD100K by the recording prefix of the file name,
Mapillary image by image. Only numpy and PIL here (the CPU tests run it on synthetic zips).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

DOMAINS = ("acdc", "bdd", "mapillary")
CONDITIONS = ("fog", "night", "rain", "snow")
N_CLASSES = 19
IGNORE = 255

# S²-Corr tools/convert_datasets_to19/mapillary.py (L. Hoyer's mapping): Mapillary v1.2 ids -> Cityscapes trainIds.
MAPILLARY_TO_TRAIN_ID = {
    13: 0, 24: 0, 41: 0,      # road, lane marking - general, manhole
    2: 1, 15: 1,              # curb, sidewalk
    17: 2, 6: 3, 3: 4,        # building, wall, fence
    45: 5, 47: 5,             # pole, utility pole
    48: 6, 50: 7,             # traffic light, traffic sign (front)
    30: 8, 29: 9, 27: 10,     # vegetation, terrain, sky
    19: 11,                   # person
    20: 12, 21: 12, 22: 12,   # bicyclist, motorcyclist, other rider
    55: 13, 61: 14, 54: 15,   # car, truck, bus
    58: 16, 57: 17, 52: 18,   # on rails, motorcycle, bicycle
}


def mapillary_lut() -> np.ndarray:
    lut = np.full(256, IGNORE, np.uint8)
    for k, v in MAPILLARY_TO_TRAIN_ID.items():
        lut[k] = v
    return lut


# ------------------------------------------------------------------ what each file is
_PATTERNS = {
    "acdc_image": re.compile(r"(?:^|/)rgb_anon/(fog|night|rain|snow)/train/([^/]+)/([^/]+)_rgb_anon\.png$"),
    "acdc_label": re.compile(r"(?:^|/)gt/(fog|night|rain|snow)/train/([^/]+)/([^/]+)_gt_labelTrainIds\.png$"),
    "bdd_image": re.compile(r"(?:^|/)images/10k/val/([^/]+)\.jpg$"),
    "bdd_label": re.compile(r"(?:^|/)labels/sem_seg/masks/val/([^/]+)\.png$"),
    "mapillary_image": re.compile(r"(?:^|/)validation/images/([^/]+)\.jpg$"),
    # v1.2 package: validation/labels; v2.0 package: validation/v1.2/labels (the v2.0 labels have other ids)
    "mapillary_label": re.compile(r"(?:^|/)validation/(?:v1\.2/)?labels/([^/]+)\.png$"),
}


def classify(rel: str) -> Optional[Tuple[str, str, Dict]]:
    """(domain, 'image'|'label', info) for a path inside a zip or a folder, None if the benchmark does not use it."""
    rel = rel.replace("\\", "/")
    for key, pat in _PATTERNS.items():
        m = pat.search(rel)
        if not m:
            continue
        dom, kind = key.split("_")
        if dom == "acdc":
            cond, seq, stem = m.groups()
            return dom, kind, {"key": f"{cond}/{seq}/{stem}", "condition": cond, "sequence": seq, "stem": stem}
        stem = m.group(1)
        return dom, kind, {"key": stem, "condition": "", "sequence": "", "stem": stem}
    return None


class Source:
    """A file found either inside a zip (zip_path, member) or on disk (path)."""

    def __init__(self, zip_path: Optional[str], member: str):
        self.zip_path, self.member = zip_path, member

    def describe(self) -> str:
        return f"{self.zip_path}:{self.member}" if self.zip_path else self.member


def scan(folder: str) -> Tuple[Dict[str, Dict[str, Dict[str, Tuple[Source, Dict]]]], List[str]]:
    """Every benchmark file under `folder` (zip members and extracted files). Returns
    ({domain: {'image'|'label': {key: (Source, info)}}}, notes)."""
    found = {d: {"image": {}, "label": {}} for d in DOMAINS}
    notes: List[str] = []
    root = Path(folder)
    if not root.exists():
        return found, [f"cartella non trovata: {folder}"]
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        dirnames.sort()
        for fn in sorted(filenames):
            p = Path(dirpath) / fn
            if fn.lower().endswith(".zip"):
                try:
                    with zipfile.ZipFile(p) as z:
                        names = z.namelist()
                except (zipfile.BadZipFile, OSError) as e:
                    notes.append(f"zip illeggibile (download incompleto?): {p.name}: {e}")
                    continue
                n_used = 0
                for name in names:
                    c = classify(name)
                    if c:
                        dom, kind, info = c
                        found[dom][kind].setdefault(info["key"], (Source(str(p), name), info))
                        n_used += 1
                notes.append(f"{p.name}: {n_used} file utili su {len(names)}")
            else:
                c = classify(str(p.relative_to(root)))
                if c:
                    dom, kind, info = c
                    found[dom][kind].setdefault(info["key"], (Source(None, str(p)), info))
    return found, notes


def _write_from(src: Source, dst: Path, zcache: Dict[str, zipfile.ZipFile]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    if src.zip_path:
        z = zcache.get(src.zip_path)
        if z is None:
            z = zcache[src.zip_path] = zipfile.ZipFile(src.zip_path)
        with z.open(src.member) as fi, open(tmp, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
    else:
        shutil.copyfile(src.member, tmp)
    os.replace(tmp, dst)


def _convert_mapillary(src: Source, dst: Path, zcache: Dict[str, zipfile.ZipFile], lut: np.ndarray) -> None:
    from PIL import Image

    if src.zip_path:
        z = zcache.get(src.zip_path)
        if z is None:
            z = zcache[src.zip_path] = zipfile.ZipFile(src.zip_path)
        with z.open(src.member) as fi:
            lab = np.asarray(Image.open(fi))
    else:
        lab = np.asarray(Image.open(src.member))
    if lab.ndim != 2:
        raise ValueError(f"etichetta Mapillary non a un canale ({lab.shape}): {src.describe()}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part.png")
    Image.fromarray(lut[lab.astype(np.int64).clip(0, 255)].astype(np.uint8), mode="L").save(tmp)
    os.replace(tmp, dst)


def relative_paths(dom: str, info: Dict) -> Tuple[str, str]:
    """Where image and label of one item go under the data folder."""
    if dom == "acdc":
        base = f"acdc/{info['condition']}/{info['sequence']}/{info['stem']}"
        return f"{base}_rgb_anon.png", f"{base}_gt_labelTrainIds.png"
    if dom == "bdd":
        return f"bdd/images/{info['stem']}.jpg", f"bdd/labels/{info['stem']}.png"
    return f"mapillary/images/{info['stem']}.jpg", f"mapillary/labels_trainid/{info['stem']}.png"


def extract(found: Dict, data_root: str, log=print) -> Dict[str, List[Dict]]:
    """Extract (once) every complete image/label pair. Returns {domain: [item]} sorted by key."""
    root = Path(data_root)
    lut = mapillary_lut()
    zcache: Dict[str, zipfile.ZipFile] = {}
    items: Dict[str, List[Dict]] = {}
    try:
        for dom in DOMAINS:
            imgs, labs = found[dom]["image"], found[dom]["label"]
            keys = sorted(set(imgs) & set(labs))
            out = []
            for i, k in enumerate(keys):
                (s_img, info), (s_lab, _) = imgs[k], labs[k]
                r_img, r_lab = relative_paths(dom, info)
                if not (root / r_img).exists():
                    _write_from(s_img, root / r_img, zcache)
                if not (root / r_lab).exists():
                    if dom == "mapillary":
                        _convert_mapillary(s_lab, root / r_lab, zcache, lut)
                    else:
                        _write_from(s_lab, root / r_lab, zcache)
                out.append({"id": f"{dom}/{k}", "image": r_img, "label": r_lab,
                            "condition": info["condition"], "sequence": info["sequence"], "stem": info["stem"]})
                if (i + 1) % 500 == 0:
                    log(f"  {dom}: {i + 1}/{len(keys)} coppie estratte")
            items[dom] = out
    finally:
        for z in zcache.values():
            z.close()
    return items


# ------------------------------------------------------------------ checks
def check_items(items: List[Dict], data_root: str, max_full: int = 50) -> Dict:
    """Image and label sizes must match for every pair (headers only); label values in {0..18, 255} on a sample."""
    from PIL import Image

    root = Path(data_root)
    bad_size, bad_vals = [], []
    for i, it in enumerate(items):
        with Image.open(root / it["image"]) as im, Image.open(root / it["label"]) as lb:
            if im.size != lb.size:
                bad_size.append(it["id"])
        if i < max_full or i % 97 == 0:
            v = np.unique(np.asarray(Image.open(root / it["label"])))
            if ((v > N_CLASSES - 1) & (v != IGNORE)).any():
                bad_vals.append(it["id"])
    return {"n": len(items), "size_mismatch": bad_size[:20], "n_size_mismatch": len(bad_size),
            "bad_label_values": bad_vals[:20], "n_bad_label_values": len(bad_vals)}


# ------------------------------------------------------------------ groups and halves
def _frame_number(stem: str) -> int:
    m = re.search(r"frame_(\d+)", stem)
    return int(m.group(1)) if m else 0


def assign_groups(dom: str, items: List[Dict], acdc_block: int = 10) -> None:
    """Group of each item (in place): images of a group always stay on the same side."""
    if dom == "acdc":
        by_seq: Dict[Tuple[str, str], List[Dict]] = {}
        for it in items:
            by_seq.setdefault((it["condition"], it["sequence"]), []).append(it)
        for (cond, seq), lst in by_seq.items():
            lst.sort(key=lambda it: (_frame_number(it["stem"]), it["stem"]))
            for j, it in enumerate(lst):
                it["group"] = f"{cond}/{seq}/b{j // acdc_block}"
    elif dom == "bdd":
        for it in items:
            it["group"] = it["stem"].split("-")[0]
    else:
        for it in items:
            it["group"] = it["stem"]


def _seed_of(*parts) -> int:
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:8], 16)


def assign_halves(dom: str, items: List[Dict], seed: int) -> Dict[str, str]:
    """{item id: 'A'|'B'}: groups shuffled with (seed, domain), then each group goes to the half with fewer images.
    Inside each ACDC condition separately, so both halves keep the four conditions in equal measure."""
    strata: Dict[str, List[Dict]] = {}
    for it in items:
        strata.setdefault(it["condition"] if dom == "acdc" else "", []).append(it)
    out: Dict[str, str] = {}
    for s in sorted(strata):
        groups: Dict[str, List[str]] = {}
        for it in strata[s]:
            groups.setdefault(it["group"], []).append(it["id"])
        names = sorted(groups)
        rng = np.random.default_rng(_seed_of(seed, dom, s))
        order = [names[i] for i in rng.permutation(len(names))]
        size = {"A": 0, "B": 0}
        for g in order:
            h = "A" if size["A"] <= size["B"] else "B"
            for iid in groups[g]:
                out[iid] = h
            size[h] += len(groups[g])
    return out


def manifest_hash(m: Dict) -> str:
    core = {d: [(it["id"], it["group"], it["halves"]) for it in m["domains"][d]["items"]] for d in m["domains"]}
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]


def build_manifest(items: Dict[str, List[Dict]], seeds: Iterable[int], acdc_block: int) -> Dict:
    seeds = list(seeds)
    m = {"version": 1, "seeds": seeds, "acdc_block": acdc_block, "domains": {}}
    for dom in DOMAINS:
        lst = [dict(it) for it in items.get(dom, [])]
        assign_groups(dom, lst, acdc_block)
        halves = {s: assign_halves(dom, lst, s) for s in seeds}
        for it in lst:
            it["halves"] = {str(s): halves[s][it["id"]] for s in seeds}
        m["domains"][dom] = {"n": len(lst), "n_groups": len({it["group"] for it in lst}), "items": lst}
    m["hash"] = manifest_hash(m)
    return m


def load_manifest(path: str) -> Dict:
    with open(path) as f:
        m = json.load(f)
    if manifest_hash(m) != m.get("hash"):
        raise RuntimeError(f"manifest {path} modificato dopo la creazione (hash diverso)")
    return m


def domain_hash(m: Dict, dom: str) -> str:
    """Hash of one domain's items, groups and halves (measurements of a domain stay valid if another is added)."""
    core = [(it["id"], it["group"], it["halves"]) for it in m["domains"][dom]["items"]]
    return hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()[:12]


def merge_manifest(old: Optional[Dict], new: Dict) -> Dict:
    """Keep every domain already frozen in `old` unchanged; add the domains that `new` completes."""
    if old is None:
        return new
    out = {k: v for k, v in old.items() if k not in ("domains", "hash")}
    out["domains"] = {}
    for dom in DOMAINS:
        o, n = old["domains"].get(dom), new["domains"].get(dom)
        out["domains"][dom] = o if (o and o.get("n")) else (n or {"n": 0, "n_groups": 0, "items": []})
    out["hash"] = manifest_hash(out)
    return out
