"""Controllo «sapere quando non si vede» (esplorativo, fuori dalla preregistrazione): dati, indizi, misure, regola.

Domanda (documento «Sapere quando non si vede», sezione 6): esiste un segnale senza etichette, preso dall'immagine o
dal modello congelato, che trova le zone illeggibili di ACDC val (le maschere «invalid» marcate da persone) nettamente
meglio della confidenza del modello?

Pieces in this module (numpy; torch only for the image operations, on any device; the model is in visibility_model.py):
  * data: ACDC val (406 images, invalid masks) and train (1600, for the reproduction and the bin calibration), read
    straight from the downloaded zips or from extracted folders; groups of consecutive frames; halves; data checks;
  * the eight suspicion cues (higher = the pixel should be unreadable);
  * per-image histograms of each cue, split by ground-truth class, invalid mask and correctness of the prediction:
    from them, exactly, the UIoU at every threshold, the oracle, «senza segnalazioni» and the AUROC;
  * the selection procedure (choose on one half, judge on the other, swap, average), the bootstrap that redoes the
    selection, and the decision rule fixed before any data (RULE_TEXT, thresholds in configs/visibilita.yaml).

UIoU (Sakaridis et al., Dark Zurich / ACDC): a flagged pixel gets the label «invalid». For class c,
  TP = pixels of class c predicted c and not flagged + pixels of class c inside the invalid mask and flagged;
  FP = pixels predicted c, not flagged, whose class is another one;
  FN = pixels of class c outside the invalid mask and flagged + pixels of class c predicted another class, not flagged.
UIoU_c = TP / (TP + FP + FN); the mean runs over the classes with at least one labelled pixel in the subset (as
detectron2's SemSegEvaluator). Never flagging gives the mIoU («senza segnalazioni»); the oracle flags exactly the
invalid mask. Pixels without a label (255) are left out of everything.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

CONDITIONS = ("fog", "night", "rain", "snow")
COND_IT = {"fog": "nebbia", "night": "notte", "rain": "pioggia", "snow": "neve"}
C19 = 19
IGNORE = 255
SEEN = (0, 1, 2, 8, 10, 11, 13)              # CS-7 trainIds: road, sidewalk, building, vegetation, sky, person, car
CS19_NAMES = ["road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign", "vegetation",
              "terrain", "sky", "person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle"]

# The eight cues, in the order of the document (section 6). Index 0 is the reference to beat (confidence).
CUES = [
    ("confidenza", "1 - probabilità della classe migliore"),
    ("entropia", "entropia normalizzata della probabilità sulle 19 classi"),
    ("luminosita", "1 - luminosità media nella finestra 31x31"),
    ("contrasto", "1 - 2 x deviazione standard della luminosità nella finestra 31x31"),
    ("nebbia", "canale scuro: minimo dei tre colori nella finestra 15x15"),
    ("disaccordo", "quante delle 3 versioni ritoccate cambiano la classe (0..3)/3"),
    ("frasi", "somiglianza massima con 6 frasi sulle condizioni - somiglianza con la classe migliore"),
    ("evidenza", "- somiglianza con il nome migliore del banco"),
]
K_CUES = len(CUES)
DISCRETE_EDGES = {5: [1.0 / 6, 0.5, 5.0 / 6]}     # cue 6 (index 5) takes the values 0, 1/3, 2/3, 1

PHRASES = ["pitch darkness", "dense fog", "blinding glare", "raindrops on the lens", "falling snow", "motion blur"]

RULE_TEXT = (
    "Regola fissata prima dei dati (documento, sezione 6). Valori giudicati sulla metà che non ha scelto, media delle "
    "due direzioni; intervalli al 95% da {bootstrap} ricampionamenti dei gruppi di fotogrammi dentro metà e condizione, "
    "rifacendo ogni volta la scelta. SOSPESO se una verifica sui dati fallisce (ogni immagine di val ha la sua maschera; "
    "zone illeggibili tra {inv_min:.0%} e {inv_max:.0%} dei pixel con etichetta): nessun numero viene letto. "
    "VIVA se G >= {viva_G} con limite basso >= {viva_G_lo}, AUROC >= {viva_auroc} e AUROC - confidenza >= "
    "{viva_diff} con limite basso > 0. MORTA se G < {morta_G} oppure AUROC < {morta_auroc}. GRIGIA altrimenti. "
    "Se il margine dell'oracolo su tutte le immagini è sotto {margine_min} punti di UIoU, la scelta si fa per AUROC e "
    "valgono solo le condizioni sull'AUROC.")


def rule_text(rule: Dict, bootstrap: int) -> str:
    return RULE_TEXT.format(bootstrap=bootstrap, **rule)


def sha12(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ------------------------------------------------------------------ data: what each file is
_PAT = {
    "image": re.compile(r"(?:^|/)rgb_anon/(fog|night|rain|snow)/(train|val)/([^/]+)/([^/]+)_rgb_anon\.png$"),
    "label": re.compile(r"(?:^|/)gt/(fog|night|rain|snow)/(train|val)/([^/]+)/([^/]+)_gt_labelTrainIds\.png$"),
    # invalid masks: ACDC ships them with the gt of train and val; the exact suffix is checked on the real files
    "inv": re.compile(r"(?:^|/)gt/(fog|night|rain|snow)/(train|val)/([^/]+)/([^/]+)_gt_(inv(?!Color)[A-Za-z]*)\.png$"),
}
_GT_ANY = re.compile(r"(?:^|/)gt/(fog|night|rain|snow)/val/[^/]+/[^/]+?_gt_([A-Za-z]+)\.png$")
INV_PRIORITY = ("invIds", "invGray", "invLabelIds", "inv")


class Source:
    """A file inside a zip (zip_path, member) or on disk (zip_path None, member = absolute path)."""

    def __init__(self, zip_path: Optional[str], member: str):
        self.zip_path, self.member = zip_path, member

    def to_json(self):
        return [self.zip_path, self.member]

    @staticmethod
    def from_json(v):
        return Source(v[0], v[1])

    def describe(self) -> str:
        return f"{Path(self.zip_path).name}:{self.member}" if self.zip_path else self.member


_ZIPS: Dict[Tuple[int, str], zipfile.ZipFile] = {}


def read_bytes(src) -> bytes:
    """Bytes of a Source (or of its json form). One open zip per process (DataLoader workers included)."""
    if isinstance(src, (list, tuple)):
        src = Source.from_json(src)
    if not src.zip_path:
        return Path(src.member).read_bytes()
    key = (os.getpid(), src.zip_path)
    z = _ZIPS.get(key)
    if z is None:
        z = _ZIPS[key] = zipfile.ZipFile(src.zip_path)
    return z.read(src.member)


def read_image(src) -> np.ndarray:
    """RGB uint8 [H, W, 3] as detectron2 read_image(format="RGB") (EXIF orientation applied)."""
    from PIL import Image, ImageOps

    with Image.open(io.BytesIO(read_bytes(src))) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"))


def read_gray(src) -> np.ndarray:
    """Single-channel uint8 [H, W] (labels, masks). A 3-channel mask is reduced to its maximum over channels."""
    from PIL import Image

    with Image.open(io.BytesIO(read_bytes(src))) as im:
        a = np.asarray(im)
    if a.ndim == 3:
        a = a.max(-1)
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    return a


def scan(folder: str) -> Tuple[Dict, List[str]]:
    """Every ACDC file this check uses under `folder` (zip members and extracted files).
    Returns ({split: {kind: {key: (Source, info)}}}, notes); kind in image, label, inv; key = cond/seq/stem."""
    found = {s: {"image": {}, "label": {}, "inv": {}} for s in ("train", "val")}
    gt_suffixes: Dict[str, int] = {}
    notes: List[str] = []
    root = Path(folder)
    if not root.exists():
        return found, [f"cartella non trovata: {folder}"]

    def add(rel: str, src: Source) -> bool:
        rel = rel.replace("\\", "/")
        m = _GT_ANY.search(rel)
        if m:
            gt_suffixes[m.group(2)] = gt_suffixes.get(m.group(2), 0) + 1
        for kind, pat in _PAT.items():
            mm = pat.search(rel)
            if not mm:
                continue
            cond, split, seq, stem = mm.group(1), mm.group(2), mm.group(3), mm.group(4)
            if kind == "inv" and stem.endswith("_gt"):
                continue
            info = {"condition": cond, "sequence": seq, "stem": stem}
            if kind == "inv":
                info["suffix"] = mm.group(5)
                key = f"{cond}/{seq}/{stem}"
                old = found[split]["inv"].get(key)
                rank = INV_PRIORITY.index(info["suffix"]) if info["suffix"] in INV_PRIORITY else len(INV_PRIORITY)
                if old is None or rank < old[2]:
                    found[split]["inv"][key] = (src, info, rank)
            else:
                found[split][kind].setdefault(f"{cond}/{seq}/{stem}", (src, info))
            return True
        return False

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
                n_used = sum(1 for name in names if add(name, Source(str(p), name)))
                if n_used:
                    notes.append(f"{p.name}: {n_used} file utili su {len(names)}")
            elif fn.lower().endswith(".png"):
                add(str(p.relative_to(root)), Source(None, str(p.resolve())))
    for split in found:
        found[split]["inv"] = {k: (v[0], v[1]) for k, v in found[split]["inv"].items()}
    found["_gt_suffixes_val"] = dict(sorted(gt_suffixes.items()))
    return found, notes


# ------------------------------------------------------------------ data: groups, halves, manifest
def _frame_order(stem: str):
    nums = re.findall(r"\d+", stem)
    return (int(nums[-1]) if nums else 0, stem)


def assign_groups(items: List[Dict], block: int) -> None:
    """Groups of `block` consecutive frames of the same recording (sequence folder), inside each condition, so that
    near-identical frames never sit on both halves. Writes item['group']."""
    by = {}
    for it in items:
        by.setdefault((it["condition"], it["sequence"]), []).append(it)
    for (cond, seq), lst in sorted(by.items()):
        lst.sort(key=lambda it: _frame_order(it["stem"]))
        for j, it in enumerate(lst):
            it["group"] = f"{cond}/{seq}/{j // block:03d}"


def assign_halves(items: List[Dict], seed: int) -> None:
    """Halves fixed once: inside each condition the groups are shuffled with the seed and each goes to the half that
    has fewer images so far (ties to A). Writes item['half'] in {'A', 'B'}."""
    rng = np.random.default_rng(int(seed))
    for cond in CONDITIONS:
        groups = sorted({it["group"] for it in items if it["condition"] == cond})
        size = {g: sum(1 for it in items if it["group"] == g) for g in groups}
        order = [groups[i] for i in rng.permutation(len(groups))]
        n = {"A": 0, "B": 0}
        side = {}
        for g in order:
            h = "A" if n["A"] <= n["B"] else "B"
            side[g] = h
            n[h] += size[g]
        for it in items:
            if it["condition"] == cond:
                it["half"] = side[it["group"]]


def build_manifest(found: Dict, cfg_data: Dict) -> Dict:
    """Val items (with groups and halves) and train items, from the scan. Pairs only (image + label [+ mask])."""
    val, train = [], []
    for key, (src, info) in sorted(found["val"]["image"].items()):
        if key not in found["val"]["label"]:
            continue
        it = dict(info, id=key, image=src.to_json(), label=found["val"]["label"][key][0].to_json())
        if key in found["val"]["inv"]:
            it["inv"] = found["val"]["inv"][key][0].to_json()
            it["inv_suffix"] = found["val"]["inv"][key][1]["suffix"]
        val.append(it)
    for key, (src, info) in sorted(found["train"]["image"].items()):
        if key in found["train"]["label"]:
            train.append(dict(info, id=key, image=src.to_json(), label=found["train"]["label"][key][0].to_json()))
    assign_groups(val, int(cfg_data["blocco"]))
    assign_halves(val, int(cfg_data["seme_meta"]))
    core = [(it["id"], it["group"], it["half"], it.get("inv_suffix")) for it in val]
    return {"val": val, "train": train, "hash": sha12(core + [it["id"] for it in train]),
            "halves_hash": sha12(core), "gt_suffixes_val": found.get("_gt_suffixes_val", {})}


def calibration_items(train: List[Dict], per_condition: int) -> List[Dict]:
    """Images of ACDC train for the bin calibration (labels never read): evenly spaced inside each condition."""
    out = []
    for cond in CONDITIONS:
        lst = sorted([it for it in train if it["condition"] == cond], key=lambda it: it["id"])
        if not lst:
            continue
        idx = np.unique(np.linspace(0, len(lst) - 1, min(per_condition, len(lst))).round().astype(int))
        out += [lst[i] for i in idx]
    return out


def check_data(man: Dict, expected: Dict, expected_train: int, inv_min: float, inv_max: float, log=print) -> Dict:
    """The two data checks of the rule (before any model output), plus counts and shapes. Reads every val label and
    mask. Returns {'ok', 'reason', ...}; ok False means SOSPESO."""
    val = man["val"]
    per = {c: sum(1 for it in val if it["condition"] == c) for c in CONDITIONS}
    res = {"per_condition": per, "n_val": len(val), "n_train": len(man["train"]), "gt_suffixes_val": man.get("gt_suffixes_val", {})}
    problems = []
    if per != {c: int(expected[c]) for c in CONDITIONS}:
        problems.append(f"immagini di val per condizione {per}, attese {dict(expected)}")
    if len(man["train"]) != int(expected_train):
        problems.append(f"immagini di train con etichetta {len(man['train'])}, attese {expected_train}")
    missing = [it["id"] for it in val if "inv" not in it]
    res["n_missing_masks"] = len(missing)
    res["inv_suffixes"] = sorted({it.get("inv_suffix") for it in val if "inv" in it})
    if missing:
        res.update(ok=False, sospeso=True, reason=(
            f"{len(missing)} immagini di val su {len(val)} senza maschera delle zone illeggibili (per esempio {missing[0]}); "
            f"suffissi trovati sotto gt/*/val: {res['gt_suffixes_val'] or 'nessuno'}"), problems=problems)
        return res
    n_lab = n_inv = n_all = n_inv_all = 0
    by_cond = {c: [0, 0] for c in CONDITIONS}
    bad_vals = shape = 0
    for i, it in enumerate(val):
        lab = read_gray(it["label"])
        inv = read_gray(it["inv"]) > 0
        if lab.shape != inv.shape:
            shape += 1
            continue
        u = np.unique(lab)
        if ((u > C19 - 1) & (u != IGNORE)).any():
            bad_vals += 1
        v = lab != IGNORE
        a, b = int(v.sum()), int((inv & v).sum())
        n_lab += a
        n_inv += b
        n_all += int(lab.size)
        n_inv_all += int(inv.sum())
        by_cond[it["condition"]][0] += a
        by_cond[it["condition"]][1] += b
        if (i + 1) % 100 == 0:
            log(f"  lette {i + 1}/{len(val)} maschere")
    frac = n_inv / max(n_lab, 1)
    # diagnosis for the report: the share over ALL pixels, and how much of the unreadable part has no label
    res.update(n_labelled=n_lab, n_invalid=n_inv, invalid_fraction=frac, shape_mismatch=shape, bad_label_values=bad_vals,
               invalid_fraction_all_pixels=n_inv_all / max(n_all, 1),
               invalid_unlabelled_share=(n_inv_all - n_inv) / max(n_inv_all, 1),
               invalid_fraction_by_condition={c: by_cond[c][1] / max(by_cond[c][0], 1) for c in CONDITIONS})
    diag = (f" (su tutti i pixel {res['invalid_fraction_all_pixels']:.2%}; dei pixel illeggibili "
            f"{res['invalid_unlabelled_share']:.0%} non ha etichetta)")
    if shape:
        problems.append(f"{shape} immagini con maschera ed etichetta di dimensioni diverse")
    if bad_vals:
        problems.append(f"{bad_vals} etichette con valori fuori da 0..18/255")
    res["problems"] = problems
    if frac < inv_min:
        res.update(ok=False, sospeso=True, reason=f"le zone illeggibili coprono {frac:.2%} dei pixel con etichetta (sotto {inv_min:.0%})" + diag)
    elif frac > inv_max:
        res.update(ok=False, sospeso=True, reason=(f"le zone illeggibili coprono {frac:.2%} dei pixel con etichetta (sopra {inv_max:.0%}): "
                                                   "forse la maschera è rovesciata" + diag))
    elif problems:
        res.update(ok=False, sospeso=False, reason="; ".join(problems))
    else:
        res.update(ok=True, sospeso=False, reason="")
    return res


# ------------------------------------------------------------------ image operations (torch, any device)
def resize_shortest_edge(img: np.ndarray, short: int, max_size: int) -> np.ndarray:
    """detectron2 ResizeShortestEdge(MIN_SIZE_TEST, MAX_SIZE_TEST) on a uint8 image (PIL bilinear)."""
    from PIL import Image

    H, W = img.shape[:2]
    scale = short / min(H, W)
    newh, neww = (short, scale * W) if H < W else (scale * H, short)
    if max(newh, neww) > max_size:
        s2 = max_size / max(newh, neww)
        newh, neww = newh * s2, neww * s2
    h, w = int(newh + 0.5), int(neww + 0.5)
    if (h, w) == (H, W):
        return img
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def luminance(img):
    """img float [3, H, W] in 0..255 -> [H, W] in 0..1 (Rec. 601 weights)."""
    return (0.299 * img[0] + 0.587 * img[1] + 0.114 * img[2]) / 255.0


def box_mean(x, k: int):
    """Mean over the k x k window centred on each pixel, over the pixels of the window that are inside the image
    (integral image in float64)."""
    import torch

    r = k // 2
    H, W = x.shape
    S = torch.zeros(H + 1, W + 1, dtype=torch.float64, device=x.device)
    S[1:, 1:] = x.double().cumsum(0).cumsum(1)
    ys = torch.arange(H, device=x.device)
    xs = torch.arange(W, device=x.device)
    y0, y1 = (ys - r).clamp(0, H), (ys + r + 1).clamp(0, H)
    x0, x1 = (xs - r).clamp(0, W), (xs + r + 1).clamp(0, W)
    tot = S[y1][:, x1] - S[y0][:, x1] - S[y1][:, x0] + S[y0][:, x0]
    cnt = ((y1 - y0)[:, None] * (x1 - x0)[None, :]).double()
    return (tot / cnt).to(x.dtype)


def min_filter(x, k: int):
    """Minimum over the k x k window centred on each pixel (pixels outside the image ignored)."""
    import torch.nn.functional as F

    return -F.max_pool2d(-x[None, None], k, stride=1, padding=k // 2)[0, 0]


def physical_cues(img_u8, win_light: int = 31, win_haze: int = 15):
    """Cues 3, 4, 5 from the original image (uint8 tensor [H, W, 3] on any device): [3, H, W] float32."""
    import torch

    x = img_u8.permute(2, 0, 1).float()
    y = luminance(x).double()
    m = box_mean(y, win_light)
    var = (box_mean(y * y, win_light) - m * m).clamp_min(0)
    dark = min_filter(x.min(0).values / 255.0, win_haze)
    return torch.stack([(1 - m).float(), (1 - 2 * var.sqrt()).float(), dark.float()])


def model_cues(p):
    """Cues 1 and 2 from the probabilities p [19, H, W] (the official output): [2, H, W] float32."""
    import math

    import torch

    p = p.float()
    s1 = 1 - p.max(0).values
    q = p / p.sum(0, keepdim=True).clamp_min(1e-12)
    ent = -(q * q.clamp_min(1e-12).log()).sum(0) / math.log(p.shape[0])
    return torch.stack([s1, ent])


def edit_brighten(img: np.ndarray, gamma: float) -> np.ndarray:
    lut = np.round(255.0 * (np.arange(256) / 255.0) ** float(gamma)).clip(0, 255).astype(np.uint8)
    return lut[img]


def edit_equalize(img: np.ndarray) -> np.ndarray:
    """Histogram equalization of the luminance (YCbCr), colours kept."""
    f = img.astype(np.float64)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = 128 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 128 + 0.5 * R - 0.418688 * G - 0.081312 * B
    y8 = np.clip(np.round(Y), 0, 255).astype(np.int64)
    hist = np.bincount(y8.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    cmin = cdf[np.flatnonzero(hist)[0]]
    n = y8.size
    lut = np.arange(256, dtype=np.float64) if n == cmin else np.round((cdf - cmin) / (n - cmin) * 255.0).clip(0, 255)
    Ye = lut[y8]
    out = np.stack([Ye + 1.402 * (Cr - 128), Ye - 0.344136 * (Cb - 128) - 0.714136 * (Cr - 128), Ye + 1.772 * (Cb - 128)], -1)
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def edit_dehaze(img: np.ndarray, win: int = 15, omega: float = 0.95, t0: float = 0.1, top: float = 0.001) -> np.ndarray:
    """Dark channel prior dehazing (He et al. 2009) without soft matting: atmospheric light = mean colour of the
    brightest `top` fraction of the dark channel; transmission smoothed with a box filter of the same window."""
    import torch

    I = torch.from_numpy(img).permute(2, 0, 1).double() / 255.0
    dark = min_filter(I.min(0).values, win)
    n = max(1, int(top * dark.numel()))
    idx = torch.topk(dark.flatten(), n).indices
    A = I.flatten(1)[:, idx].mean(1).clamp_min(1e-3)
    t = 1 - omega * min_filter((I / A[:, None, None]).min(0).values, win)
    t = box_mean(t, win).clamp_min(t0)
    J = (I - A[:, None, None]) / t + A[:, None, None]
    return (J.clamp(0, 1) * 255).round().permute(1, 2, 0).to(torch.uint8).numpy()


def edits(img: np.ndarray, cfg: Dict) -> List[np.ndarray]:
    """The three edited versions of cue 6, in order: brightened, contrast-equalized, dehazed."""
    return [edit_brighten(img, cfg["gamma"]), edit_equalize(img),
            edit_dehaze(img, int(cfg["finestra_nebbia"]), float(cfg["omega"]), float(cfg["t0"]), float(cfg["quota_luce"]))]


# ------------------------------------------------------------------ the name bank of cue 8
VOCAB_SYNONYMS = {
    "road": ["road", "route", "street", "roadway"], "sidewalk": ["sidewalk", "pavement"],
    "building": ["building", "edifice"], "wall": ["wall"], "fence": ["fence", "fencing"], "pole": ["pole"],
    "traffic light": ["traffic light", "traffic signal", "stoplight", "stop light"],
    "traffic sign": ["traffic sign", "street sign", "road sign"],
    "vegetation": ["vegetation", "plant", "flora", "plant life"], "terrain": ["terrain"], "sky": ["sky"],
    "person": ["person", "individual", "someone", "somebody", "people", "pedestrian"],
    "rider": ["rider", "cyclist", "bicyclist", "motorcyclist"],
    "car": ["car", "auto", "automobile", "motorcar"], "truck": ["truck", "motortruck"],
    "bus": ["bus", "autobus", "motorbus", "motorcoach", "omnibus"], "train": ["train", "railway train"],
    "motorcycle": ["motorcycle", "motorbike"], "bicycle": ["bicycle", "bike"],
}


def _clean(name: str) -> str:
    s = name.replace("_", " ").replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", s).strip()


def _key(name: str) -> str:
    s = re.sub(r"\([^)]*\)", " ", _clean(name).lower())
    return re.sub(r"\s+", " ", s).strip(" ,.-")


def bank_names(path: str) -> Tuple[List[str], Dict]:
    """ADE20K-847 + LVIS + Objects365 names (configs/visibilita_banca.json): cleaned, duplicates removed (same key
    without the part in brackets), entries whose name or synonym is one of the 19 vocabulary names or their
    synonyms removed. First source wins. Returns (names, info)."""
    d = json.loads(Path(path).read_text())
    excluded = {_key(s) for syn in VOCAB_SYNONYMS.values() for s in syn}
    entries = []
    for a in d["ade847"]:
        parts = [p for p in str(a).split(",") if p.strip()]
        entries.append(("ade847", _clean(parts[0]), [_key(p) for p in parts]))
    for e in d["lvis"]:
        entries.append(("lvis", _clean(e["name"]), [_key(e["name"])] + [_key(s) for s in e.get("synonyms", [])]))
    for n in d["objects365"]:
        entries.append(("objects365", _clean(n).lower(), [_key(p) for p in re.split(r"/", n)] + [_key(n)]))
    seen, names = set(), []
    n_excl = n_dup = 0
    by_src = {"ade847": 0, "lvis": 0, "objects365": 0}
    for src, name, keys in entries:
        keys = [k for k in keys if k]
        if any(k in excluded for k in keys):
            n_excl += 1
            continue
        if keys[0] in seen or not name:
            n_dup += 1
            continue
        seen.add(keys[0])
        names.append(name)
        by_src[src] += 1
    info = {"n": len(names), "per_fonte": by_src, "esclusi_vocabolario": n_excl, "doppioni": n_dup,
            "hash": sha12(names), "fonti": {k: v.get("sha256_16") for k, v in d.get("fonti", {}).items()}}
    return names, info


# ------------------------------------------------------------------ bins and per-image histograms
def quantile_edges(samples: Sequence[np.ndarray], n_bins: int) -> List[List[float]]:
    """Bin edges per cue from a label-free sample of pixels (calibration images of ACDC train): n_bins - 1 interior
    quantiles, duplicates removed; cue 6 has fixed edges between its four values."""
    out = []
    for k, s in enumerate(samples):
        if k in DISCRETE_EDGES:
            out.append(list(DISCRETE_EDGES[k]))
            continue
        q = np.quantile(np.asarray(s, np.float64), np.arange(1, n_bins) / n_bins)
        out.append([float(v) for v in np.unique(q.astype(np.float32))])
    return out


def image_histograms(cues, edges, label, pred, inv, n_bins: int):
    """Per-image counts (torch tensors on one device -> numpy uint32):
      H1 [K, 19, 2, 2, B]: labelled pixels by class (GT), invalid mask (0/1), prediction correct (0/1), cue bin;
      H2 [K, 19, 2, B]:    wrongly predicted labelled pixels by PREDICTED class, invalid mask, cue bin.
    Bin b of cue k holds the pixels with edges[b-1] <= s < edges[b]."""
    import torch

    valid = label != IGNORE
    h = label[valid].long()
    pr = pred[valid].long()
    j = inv[valid].long()
    ok = (h == pr).long()
    wrong = ok == 0
    K = cues.shape[0]
    H1 = np.zeros((K, C19 * 4 * n_bins), np.uint32)
    H2 = np.zeros((K, C19 * 2 * n_bins), np.uint32)
    base1 = ((h * 2 + j) * 2 + ok) * n_bins
    base2 = ((pr * 2 + j) * n_bins)[wrong]
    for k in range(K):
        e = torch.as_tensor(edges[k], dtype=torch.float32, device=cues.device)
        b = torch.bucketize(cues[k][valid].float().contiguous(), e, right=True)
        H1[k] = torch.bincount(base1 + b, minlength=C19 * 4 * n_bins).cpu().numpy().astype(np.uint32)
        H2[k] = torch.bincount(base2 + b[wrong], minlength=C19 * 2 * n_bins).cpu().numpy().astype(np.uint32)
    return H1.reshape(K, C19, 2, 2, n_bins), H2.reshape(K, C19, 2, n_bins)


# ------------------------------------------------------------------ measures from histograms
def curves(H1: np.ndarray, H2: np.ndarray) -> np.ndarray:
    """mUIoU in points for every cue and threshold index t = 0..B: the pixels in bins >= t are flagged.
    t = B flags nothing (= mIoU), t = 0 flags everything. Returns [K, B + 1]."""
    H1 = H1.astype(np.float64)
    H2 = H2.astype(np.float64)
    K, C, _, _, B = H1.shape
    c1 = np.concatenate([np.zeros(H1.shape[:-1] + (1,)), np.cumsum(H1, -1)], -1)      # bins < t: not flagged
    tot1 = c1[..., -1:]
    c2 = np.concatenate([np.zeros(H2.shape[:-1] + (1,)), np.cumsum(H2, -1)], -1)
    fl = tot1 - c1                                                                  # flagged
    TP = c1[:, :, :, 1, :].sum(2) + fl[:, :, 1, :, :].sum(2)
    FN = fl[:, :, 0, :, :].sum(2) + c1[:, :, :, 0, :].sum(2)
    FP = c2.sum(2)
    gt = tot1[..., 0].sum((2, 3))                                                   # [K, C]
    den = TP + FP + FN
    iou = np.where(den > 0, TP / np.maximum(den, 1e-300), 0.0)
    use = (gt > 0)[:, :, None]
    n = use.sum(1)
    return 100.0 * (iou * use).sum(1) / np.maximum(n, 1)


def none_and_oracle(H1: np.ndarray, H2: np.ndarray) -> Tuple[float, float]:
    """(«senza segnalazioni», oracolo) in points, from cue 0's histograms (the same for every cue)."""
    h1 = H1[0].astype(np.float64).sum(-1)          # [C, J, ok]
    h2 = H2[0].astype(np.float64).sum(-1)          # [C, J]
    gt = h1.sum((1, 2))
    use = gt > 0
    tp_n = h1[:, :, 1].sum(1)
    fp_n = h2.sum(1)
    fn_n = h1[:, :, 0].sum(1)
    tp_o = h1[:, 0, 1] + h1[:, 1, :].sum(1)
    fp_o = h2[:, 0]
    fn_o = h1[:, 0, 0]

    def m(tp, fp, fn):
        den = tp + fp + fn
        iou = np.where(den > 0, tp / np.maximum(den, 1e-300), 0.0)
        return 100.0 * float(iou[use].sum() / max(use.sum(), 1))

    return m(tp_n, fp_n, fn_n), m(tp_o, fp_o, fn_o)


def auroc_from_hist(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(score of a positive > score of a negative) + half the ties, with scores binned (pos, neg: counts per bin)."""
    pos = pos.astype(np.float64)
    neg = neg.astype(np.float64)
    P, N = pos.sum(), neg.sum()
    if P == 0 or N == 0:
        return float("nan")
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (P * N))


def aurocs(H1: np.ndarray, classes: Optional[Sequence[int]] = None) -> np.ndarray:
    """AUROC of every cue, invalid (positive) vs valid labelled pixels; optionally only pixels of some GT classes."""
    h = H1.astype(np.float64)
    if classes is not None:
        h = h[:, list(classes)]
    pos = h[:, :, 1].sum((1, 2))
    neg = h[:, :, 0].sum((1, 2))
    return np.array([auroc_from_hist(pos[k], neg[k]) for k in range(h.shape[0])])


def best_threshold(curve: np.ndarray) -> int:
    """Threshold index with the highest mUIoU; ties go to the threshold that flags fewer pixels."""
    t = len(curve) - 1 - int(np.argmax(curve[::-1]))
    return t


def summarize(H1: np.ndarray, H2: np.ndarray) -> Dict:
    """Everything the procedure needs from one subset of images."""
    cv = curves(H1, H2)
    none, orc = none_and_oracle(H1, H2)
    return {"curves": cv, "none": none, "oracle": orc, "auroc": aurocs(H1)}


def g_of(u: float, none: float, oracle: float) -> float:
    d = oracle - none
    return float((u - none) / d) if d > 1e-9 else float("nan")


def procedure(SA: Dict, SB: Dict, mode: str) -> Dict:
    """Choose on one half, judge on the other, swap, average. mode 'G' chooses by G (threshold chosen by UIoU),
    mode 'auroc' by AUROC. Returns the judged values and the choices."""
    out = {"dir": []}
    for X, Y, name in ((SA, SB, "A->B"), (SB, SA, "B->A")):
        t = np.array([best_threshold(X["curves"][k]) for k in range(K_CUES)])
        gX = np.array([g_of(X["curves"][k, t[k]], X["none"], X["oracle"]) for k in range(K_CUES)])
        if mode == "auroc":
            score = np.nan_to_num(X["auroc"], nan=-np.inf)
        else:
            score = np.nan_to_num(gX, nan=-np.inf)
        c = int(np.argmax(score))
        gY = g_of(Y["curves"][c, t[c]], Y["none"], Y["oracle"])
        g_conf = g_of(Y["curves"][0, t[0]], Y["none"], Y["oracle"])
        out["dir"].append({"name": name, "choice": c, "t": int(t[c]), "t_conf": int(t[0]), "G": gY, "G_conf": g_conf,
                           "auroc": float(Y["auroc"][c]), "auroc_conf": float(Y["auroc"][0]),
                           "G_choice_side": [float(v) for v in gX],
                           "uiou": float(Y["curves"][c, t[c]]), "none": Y["none"], "oracle": Y["oracle"]})
    d = out["dir"]
    out["G"] = float(np.mean([x["G"] for x in d]))
    out["G_conf"] = float(np.mean([x["G_conf"] for x in d]))
    out["auroc"] = float(np.mean([x["auroc"] for x in d]))
    out["auroc_conf"] = float(np.mean([x["auroc_conf"] for x in d]))
    out["diff"] = out["auroc"] - out["auroc_conf"]
    out["choices"] = [x["choice"] for x in d]
    return out


def cross_fitted_table(SA: Dict, SB: Dict) -> List[Dict]:
    """Every cue judged like the chosen one: threshold chosen on one half, G and AUROC on the other, averaged."""
    rows = []
    for k in range(K_CUES):
        g, a = [], []
        for X, Y in ((SA, SB), (SB, SA)):
            t = best_threshold(X["curves"][k])
            g.append(g_of(Y["curves"][k, t], Y["none"], Y["oracle"]))
            a.append(float(Y["auroc"][k]))
        rows.append({"cue": k, "name": CUES[k][0], "G": float(np.mean(g)), "auroc": float(np.mean(a))})
    return rows


# ------------------------------------------------------------------ groups, bootstrap, decision
def group_sums(per_image, items: List[Dict]):
    """Histograms summed per group of frames; per_image may be any iterable of (H1, H2) in the order of items (read
    lazily, so the 406 images are never all in memory). Returns (keys, H1g [G, ...] float64, H2g, half, condition)."""
    keys = sorted({it["group"] for it in items})
    gi = {g: i for i, g in enumerate(keys)}
    H1g = H2g = None
    half = [""] * len(keys)
    cond = [""] * len(keys)
    n = 0
    for (h1, h2), it in zip(per_image, items):
        if H1g is None:
            H1g = np.zeros((len(keys),) + h1.shape, np.float64)
            H2g = np.zeros((len(keys),) + h2.shape, np.float64)
        i = gi[it["group"]]
        H1g[i] += h1
        H2g[i] += h2
        half[i], cond[i] = it["half"], it["condition"]
        n += 1
    if n != len(items):
        raise RuntimeError(f"istogrammi per {n} immagini su {len(items)}")
    return keys, H1g, H2g, np.array(half), np.array(cond)


def analyse(H1g, H2g, half, cond, rule: Dict, n_boot: int, seed: int, log=print) -> Dict:
    """Main estimate, mode, chosen cue, bootstrap CIs, descriptive numbers. Pure function of the group sums."""
    A, B = half == "A", half == "B"
    SA = summarize(H1g[A].sum(0), H2g[A].sum(0))
    SB = summarize(H1g[B].sum(0), H2g[B].sum(0))
    H1all, H2all = H1g.sum(0), H2g.sum(0)
    Sall = summarize(H1all, H2all)
    margin = Sall["oracle"] - Sall["none"]
    mode = "G" if margin >= float(rule["margine_min"]) else "auroc"
    main = procedure(SA, SB, mode)
    if main["choices"][0] == main["choices"][1]:
        chosen = main["choices"][0]
    else:
        t_all = [best_threshold(Sall["curves"][k]) for k in range(K_CUES)]
        g_all = [g_of(Sall["curves"][k, t_all[k]], Sall["none"], Sall["oracle"]) for k in range(K_CUES)]
        score = Sall["auroc"] if mode == "auroc" else np.array(g_all)
        chosen = int(np.argmax(np.nan_to_num(score, nan=-np.inf)))
    # bootstrap: groups resampled with replacement inside each (half, condition) cell; the procedure is redone
    rng = np.random.default_rng(int(seed))
    cells = [np.flatnonzero((half == h) & (cond == c)) for h in ("A", "B") for c in CONDITIONS]
    cells = [c for c in cells if len(c)]
    stats = {"G": [], "auroc": [], "diff": [], "G_conf": []}
    choices = np.zeros(K_CUES, int)
    iA, iB = np.flatnonzero(A), np.flatnonzero(B)
    H1A, H2A, H1B, H2B = H1g[iA], H2g[iA], H1g[iB], H2g[iB]
    for r in range(int(n_boot)):
        w = np.zeros(len(half))
        for c in cells:
            np.add.at(w, rng.choice(c, size=len(c), replace=True), 1.0)
        wa, wb = w[iA], w[iB]
        sa = summarize(np.tensordot(wa, H1A, 1), np.tensordot(wa, H2A, 1))
        sb = summarize(np.tensordot(wb, H1B, 1), np.tensordot(wb, H2B, 1))
        pr = procedure(sa, sb, mode)
        for k in stats:
            stats[k].append(pr[k])
        for c in pr["choices"]:
            choices[c] += 1
        if (r + 1) % 200 == 0:
            log(f"  ricampionamenti {r + 1}/{n_boot}")

    def ci(v):
        v = np.asarray(v, np.float64)
        v = v[np.isfinite(v)]
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2

    R = {"mode": mode, "margin_all": margin, "none_all": Sall["none"], "oracle_all": Sall["oracle"],
         "main": main, "chosen": chosen, "ci": {k: ci(v) for k, v in stats.items()},
         "boot_choice_freq": (choices / max(1, 2 * int(n_boot))).tolist(),
         "table": cross_fitted_table(SA, SB), "auroc_all": Sall["auroc"].tolist(),
         "conf_auroc_seen": float(aurocs(H1all[:1], SEEN)[0]),
         "conf_auroc_unseen": float(aurocs(H1all[:1], [c for c in range(C19) if c not in SEEN])[0]),
         "halves": {"A": {"none": SA["none"], "oracle": SA["oracle"]}, "B": {"none": SB["none"], "oracle": SB["oracle"]}}}
    per = {}
    for c in CONDITIONS:
        m = cond == c
        if not m.any():
            continue
        h1, h2 = H1g[m].sum(0), H2g[m].sum(0)
        nn, oo = none_and_oracle(h1, h2)
        au = aurocs(h1)
        per[c] = {"none": nn, "oracle": oo, "auroc_chosen": float(au[chosen]), "auroc_conf": float(au[0]),
                  "invalid_fraction": float(h1[0, :, 1].sum() / max(h1[0].sum(), 1))}
    R["per_condition"] = per
    return R


def decide(R: Optional[Dict], rule: Dict, data: Dict) -> Tuple[str, str]:
    """Decision of the rule (RULE_TEXT). data: result of check_data."""
    if not data.get("ok", False):
        return "SOSPESO", data.get("reason", "verifica sui dati non passata")
    m, ci = R["main"], R["ci"]
    a, d, d_lo = m["auroc"], m["diff"], ci["diff"][0]
    if R["mode"] == "auroc":
        if a >= rule["viva_auroc"] and d >= rule["viva_diff"] and d_lo > 0:
            return "VIVA", "solo AUROC (margine dell'oracolo troppo piccolo): AUROC e distacco dalla confidenza sopra soglia"
        if a < rule["morta_auroc"]:
            return "MORTA", f"solo AUROC: AUROC {a:.3f} sotto {rule['morta_auroc']}"
        return "GRIGIA", "solo AUROC: né VIVA né MORTA"
    g, g_lo = m["G"], ci["G"][0]
    if g >= rule["viva_G"] and g_lo >= rule["viva_G_lo"] and a >= rule["viva_auroc"] and d >= rule["viva_diff"] and d_lo > 0:
        return "VIVA", "G, AUROC e distacco dalla confidenza sopra soglia"
    if g < rule["morta_G"] or a < rule["morta_auroc"]:
        why = []
        if g < rule["morta_G"]:
            why.append(f"G {g:.2f} sotto {rule['morta_G']}")
        if a < rule["morta_auroc"]:
            why.append(f"AUROC {a:.3f} sotto {rule['morta_auroc']}")
        return "MORTA", ", ".join(why)
    miss = []
    if not (g >= rule["viva_G"] and g_lo >= rule["viva_G_lo"]):
        miss.append("G")
    if a < rule["viva_auroc"]:
        miss.append("AUROC")
    if not (d >= rule["viva_diff"] and d_lo > 0):
        miss.append("distacco dalla confidenza")
    return "GRIGIA", "manca per VIVA: " + ", ".join(miss)


NEXT = {
    "VIVA": "secondo controllo su ACDC-41 (separare visibilità e novità); se l'indizio scelto è fisico (3, 4, 5) il metodo dovrà batterlo",
    "GRIGIA": "un solo tentativo con la piccola testa allenata sui degradi simulati di Cityscapes train (codice da scrivere solo ora); un secondo GRIGIA vale MORTA",
    "MORTA": "la linea si chiude; la riserva (telemetria come etichetta gratuita) avrà un suo controllo con una sua regola",
    "SOSPESO": "nessun numero letto: si decide insieme come procedere",
}


def fmt_ci(v) -> str:
    return f"[{v[0]:.2f}, {v[1]:.2f}]"


def short_report(R: Optional[Dict], decision: Tuple[str, str], data: Dict, model: Dict, reg: Dict) -> str:
    L = []
    when = f"registrata {reg['created']}" if reg.get("created") else "non registrata: le verifiche sui dati vengono prima"
    L.append(f"Controllo «sapere quando non si vede» · codice {reg.get('git_commit', '?')} · regola {reg.get('rule_hash', '?')} {when}")
    pc = data.get("per_condition", {})
    L.append("Dati: ACDC val " + str(data.get("n_val", "?")) + " (" + ", ".join(f"{COND_IT[c]} {pc.get(c, 0)}" for c in CONDITIONS)
             + f") · maschere {', '.join(s for s in data.get('inv_suffixes', []) if s) or 'nessuna'}")
    if "invalid_fraction" in data:
        ib = data.get("invalid_fraction_by_condition", {})
        L.append(f"Zone illeggibili: {data['invalid_fraction']:.1%} dei pixel con etichetta ("
                 + ", ".join(f"{COND_IT[c]} {ib.get(c, 0):.1%}" for c in CONDITIONS) + ")")
    if model:
        L.append("Modello: " + model.get("line", "?"))
    if R is not None:
        hv = reg.get("halves_counts", {})
        if hv:
            L.append("Metà: " + " · ".join(f"{h} " + "/".join(str(hv[h].get(c, 0)) for c in CONDITIONS) for h in ("A", "B"))
                     + " (nebbia/notte/pioggia/neve), gruppi di fotogrammi consecutivi")
        L.append(f"Su tutte le immagini: mIoU senza segnalazioni {R['none_all']:.1f} · oracolo {R['oracle_all']:.1f} · "
                 f"margine {R['margin_all']:.1f} punti" + ("" if R["mode"] == "G" else " (sotto la soglia: vale solo l'AUROC)"))
        L.append(f"Confidenza: AUROC {R['auroc_all'][0]:.3f} (pixel di classi viste {R['conf_auroc_seen']:.3f}, "
                 f"mai viste {R['conf_auroc_unseen']:.3f})")
        L.append("Indizi, giudicati sulla metà che non ha scelto (media delle due direzioni):")
        for row in R["table"]:
            L.append(f"  {row['cue'] + 1}. {row['name']:<11} AUROC {row['auroc']:.3f} · G {row['G']:+.2f}")
        d = R["main"]["dir"]
        L.append(f"Scelta: metà A -> indizio {d[0]['choice'] + 1} ({CUES[d[0]['choice']][0]}), "
                 f"metà B -> indizio {d[1]['choice'] + 1} ({CUES[d[1]['choice']][0]}); indizio scelto "
                 f"{R['chosen'] + 1} ({CUES[R['chosen']][0]})")
        m, ci = R["main"], R["ci"]
        L.append(f"Giudizio della procedura: G {m['G']:+.2f} {fmt_ci(ci['G'])} · AUROC {m['auroc']:.3f} "
                 f"[{ci['auroc'][0]:.3f}, {ci['auroc'][1]:.3f}] · AUROC - confidenza {m['diff']:+.3f} "
                 f"[{ci['diff'][0]:+.3f}, {ci['diff'][1]:+.3f}] · G della confidenza {m['G_conf']:+.2f}")
        L.append("Per condizione (descrittivo): " + " · ".join(
            f"{COND_IT[c]} mIoU {v['none']:.1f}/oracolo {v['oracle']:.1f}, AUROC scelto {v['auroc_chosen']:.3f} "
            f"vs confidenza {v['auroc_conf']:.3f}" for c, v in R["per_condition"].items()))
    L.append(f"DECISIONE: {decision[0]} ({decision[1]})")
    L.append(f"Prossimo passo: {NEXT[decision[0]]}")
    return "\n".join(L)
