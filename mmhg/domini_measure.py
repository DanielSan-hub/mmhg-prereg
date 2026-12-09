"""GPU measurement of the per-domain correction study on the official S²-Corr ViT-L checkpoint (CS-7).

For every image of ACDC-19, BDD-19 and Mapi-19 and every configuration below, the OFFICIAL forward pass
(S2Corr.inference_sliding_window, unchanged) gives the probabilities at the original resolution; we keep
  * the confusion matrix of the whole image and of its left part (split-half control per image);
  * the logits log(p / (1 - p)) of all 19 classes at sampled pixels (for the per-class offsets).
Configurations (`configs`): S²-Corr as released ("base": alpha 1, the official 10 "multi_domain" templates);
alpha in corrections.alphas with the official templates (CLIP weights theta_pre + alpha (theta_ft - theta_pre),
image AND text towers, only the tensors that training changed); the other template sets at alpha 1.

Only two things are touched, both from outside the official code: the CLIP weights (copied in place) and the
predictor's text-embedding cache, which the official forward reads under the key "default" (we put there the
embeddings computed by the official get_text_embeds for the configuration's weights and templates). For the
configurations that share the image weights (alpha 1) the dense CLIP features of an image are computed once
(memo on clip_model.encode_dense, which also replays the two hooked layers). `code_check` verifies on real images
that all of this gives exactly the output of the untouched official call.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

C19 = 19
IGNORE = 255
SINGLE_TEMPLATE = ["A photo of a {} in the scene"]       # S²-Corr's "single" prompt type


# ------------------------------------------------------------------ configurations
def config_list(corr: Dict) -> List[Dict]:
    """Ordered so that the alpha = 1 configurations come first (they share the image features)."""
    cfgs = [{"name": "base", "alpha": 1.0, "templates": "multi_domain"}]
    cfgs += [{"name": f"t_{t}", "alpha": 1.0, "templates": t} for t in corr["templates"]]
    for a in sorted((float(x) for x in corr["alphas"]), reverse=True):
        if a == 1.0:
            continue
        cfgs.append({"name": f"a{a:g}", "alpha": a, "templates": "multi_domain"})
    return cfgs


def template_sets(official: Sequence[str]) -> Dict[str, List[str]]:
    from s2_corr.third_party import imagenet_templates as IT    # official lists (S2_CorrPredictor)
    return {"multi_domain": list(official), "single": list(SINGLE_TEMPLATE),
            "imagenet_select": list(IT.IMAGENET_TEMPLATES_SELECT), "imagenet": list(IT.IMAGENET_TEMPLATES)}


# ------------------------------------------------------------------ the official model, with theta_pre kept aside
def build_official(cfg: Dict):
    """Official ViT-L S²-Corr: built from its config (which loads the pre-trained EVA02-CLIP-L into the CLIP
    towers), theta_pre copied, then the released CS-7 checkpoint loaded. Returns (model, d2cfg, theta_pre, info)."""
    import torch
    from mmhg import s2corr_bridge as B

    m = cfg["model"]
    for p, what in ((m["eva_weights"], "pesi EVA02-CLIP-L"), (m["checkpoint"], "checkpoint ufficiale")):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{what} non trovato: {p} (lancia prima ./domini.sh dati)")
    torch.set_float32_matmul_precision("high")                 # as the official train_net.main
    opts = ["SEED", "0", "MODEL.SEM_SEG_HEAD.CACHE_DIR", m["eva_weights"],
            "MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON", m["class_json"]] + list(m.get("opts", []))
    model, d2cfg = B.build_model(cfg["paths"]["s2corr_repo"], m["config"], "", opts, device=m.get("device", "cuda"))
    torch.backends.cudnn.benchmark = False
    clip = model.sem_seg_head.predictor.clip_model
    theta_pre = {n: p.detach().clone() for n, p in clip.named_parameters()}
    sd = torch.load(m["checkpoint"], map_location="cpu")
    sd = sd.get("model", sd)
    res = model.load_state_dict(sd, strict=False)
    params = {n for n, _ in model.named_parameters()}
    missing = [k for k in res.missing_keys if k in params]
    if missing:
        raise RuntimeError(f"il checkpoint non contiene {len(missing)} parametri del modello, per esempio {missing[:3]}")
    model.eval()
    info = {"unexpected_keys": len(res.unexpected_keys), "min_size_test": int(d2cfg.INPUT.MIN_SIZE_TEST),
            "max_size_test": int(d2cfg.INPUT.MAX_SIZE_TEST), "sw_out_res": list(d2cfg.TEST.SW_OUT_RES),
            "sw_kernel": int(d2cfg.TEST.SW_KERNEL)}
    return model, d2cfg, theta_pre, info


class Corrector:
    """Switches CLIP weights and text embeddings between configurations; memo of the image features."""

    def __init__(self, model, theta_pre: Dict, configs: List[Dict], templates: Dict[str, List[str]]):
        import torch

        self.model = model
        self.pr = model.sem_seg_head.predictor
        self.clip = self.pr.clip_model
        self.configs = configs
        self.templates = templates
        self.official_templates = list(self.pr.prompt_templates)
        named = dict(self.clip.named_parameters())
        self.params = {}
        self.pre, self.ft = {}, {}
        for n, p in named.items():
            pre = theta_pre[n].to(p.device, p.dtype)
            if not torch.equal(pre, p.detach()):
                self.params[n] = p
                self.pre[n] = pre
                self.ft[n] = p.detach().clone()
        self.alpha = 1.0
        self.emb: Dict[str, "torch.Tensor"] = {}
        self.key = None
        self._memo = {"key": None, "out": None, "layers": None}
        self._orig_encode = self.clip.encode_dense
        self.clip.encode_dense = self._encode_dense_memo

    # -- weights
    def delta_report(self) -> Dict:
        kinds: Dict[str, int] = {}
        rel = []
        for n in self.params:
            if ".attn.q_proj." in n or ".attn.v_proj." in n:
                k = "visivi q/v"
            elif "in_proj" in n:
                k = "testo in_proj"
            else:
                k = "altri"
            kinds[k] = kinds.get(k, 0) + 1
            d = (self.ft[n] - self.pre[n]).float()
            rel.append(float(d.norm() / self.pre[n].float().norm().clamp_min(1e-12)))
        n_par = sum(int(p.numel()) for p in self.params.values())
        return {"n_tensors": len(self.params), "kinds": kinds, "n_params": n_par,
                "rel_change_median": float(np.median(rel)) if rel else 0.0,
                "rel_change_max": float(np.max(rel)) if rel else 0.0}

    def set_alpha(self, a: float) -> None:
        import torch

        a = float(a)
        if a == self.alpha:
            return
        with torch.no_grad():
            for n, p in self.params.items():
                if a == 1.0:
                    p.copy_(self.ft[n])
                else:
                    p.copy_(torch.lerp(self.pre[n], self.ft[n], a))
        self.alpha = a

    # -- text
    def prepare_text(self) -> None:
        """Embeddings of every configuration, computed by the official get_text_embeds with its weights."""
        import torch

        for c in self.configs:
            self.set_alpha(c["alpha"])
            self.pr.cache.clear()
            with torch.no_grad():
                e = self.pr.get_text_embeds(self.pr.test_class_texts, self.templates[c["templates"]],
                                            self.pr.clip_model, None, cache_key="__domini__")
            self.emb[c["name"]] = e.detach().clone()
            self.pr.cache.clear()
        self.set_alpha(1.0)

    # -- image features
    def _encode_dense_memo(self, x, *a, **k):
        key = self.key
        if key is not None and self._memo["key"] == key:
            self.model.layers.extend(self._memo["layers"])          # what the forward hooks would append
            return self._memo["out"]
        n0 = len(self.model.layers)
        out = self._orig_encode(x, *a, **k)
        if key is not None:
            self._memo.update(key=key, out=out, layers=list(self.model.layers[n0:]))
        return out

    def forget(self) -> None:
        self._memo.update(key=None, out=None, layers=None)

    # -- one forward pass
    def probs(self, inp: Dict, cfg: Dict, image_key=None):
        """Official forward with the configuration's weights and text: [C, H, W] probabilities."""
        import torch

        self.set_alpha(cfg["alpha"])
        self.pr.cache.clear()
        self.pr.cache["default"] = self.emb[cfg["name"]]
        self.pr.prompt_templates = self.templates[cfg["templates"]]
        self.key = None if image_key is None else (image_key, cfg["alpha"])
        try:
            with torch.no_grad():
                return self.model([inp])[0]["sem_seg"]
        finally:
            self.key = None
            self.pr.cache.clear()
            self.pr.prompt_templates = self.official_templates

    def official_probs(self, inp: Dict):
        """The untouched official call: theta_ft, official templates, text computed by the predictor itself."""
        import torch

        self.set_alpha(1.0)
        self.forget()
        self.pr.cache.clear()
        self.pr.prompt_templates = self.official_templates
        with torch.no_grad():
            out = self.model([inp])[0]["sem_seg"]
        self.pr.cache.clear()
        return out


# ------------------------------------------------------------------ data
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


def read_rgb(path: str) -> np.ndarray:
    """detectron2 read_image(format="RGB"): EXIF orientation applied, then RGB."""
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        return np.asarray(im.convert("RGB"))


def split_column(lab: np.ndarray) -> int:
    """Column c: [0, c) and [c, W) hold (almost) the same number of valid pixels (as the preregistration's E1)."""
    per_col = (lab != IGNORE).sum(0)
    total = int(per_col.sum())
    w = int(lab.shape[1])
    if total == 0 or w < 2:
        return max(1, w // 2)
    c = int(np.searchsorted(np.cumsum(per_col), total / 2.0)) + 1
    return int(min(max(c, 1), w - 1))


def sample_pixels(lab: np.ndarray, k: int, seed_key: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Up to k pixels per ground-truth class, with weight (class pixels) / (sampled). Returns ys, xs, y, w."""
    rng = np.random.default_rng(int(hashlib.sha256(seed_key.encode()).hexdigest()[:8], 16))
    flat = lab.reshape(-1)
    ys, xs, yy, ww = [], [], [], []
    for c in range(C19):
        idx = np.flatnonzero(flat == c)
        if len(idx) == 0:
            continue
        kc = min(k, len(idx))
        pick = np.sort(rng.choice(len(idx), size=kc, replace=False))
        sel = idx[pick]
        ys.append(sel // lab.shape[1]); xs.append(sel % lab.shape[1])
        yy.append(np.full(kc, c, np.uint8)); ww.append(np.full(kc, len(idx) / kc, np.float32))
    if not ys:
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0, np.uint8), np.zeros(0, np.float32)
    return np.concatenate(ys), np.concatenate(xs), np.concatenate(yy), np.concatenate(ww)


class DomainImages:
    """torch Dataset over one domain of the manifest: resized image, label, split column, sampled pixels."""

    def __init__(self, items: List[Dict], data_root: str, short: int, max_size: int, k: int):
        self.items, self.root, self.short, self.max_size, self.k = items, Path(data_root), short, max_size, k

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        from PIL import Image

        it = self.items[i]
        img = read_rgb(str(self.root / it["image"]))
        lab = np.asarray(Image.open(self.root / it["label"]), dtype=np.uint8)
        exif_ignored = False
        if lab.shape != img.shape[:2]:          # EXIF rotation that the label does not have: read the raw pixels
            with Image.open(self.root / it["image"]) as im:
                raw = np.asarray(im.convert("RGB"))
            if raw.shape[:2] == lab.shape:
                img, exif_ignored = raw, True
        H, W = img.shape[:2]
        if lab.shape != (H, W):
            return {"index": i, "error": f"immagine {W}x{H} ed etichetta {lab.shape[1]}x{lab.shape[0]} diverse"}
        x = resize_shortest_edge(img, self.short, self.max_size)
        ys, xs, yy, ww = sample_pixels(lab, self.k, it["id"])
        return {"index": i, "image": np.ascontiguousarray(x.transpose(2, 0, 1)), "label": lab, "H": H, "W": W,
                "col": split_column(lab), "ys": ys, "xs": xs, "y": yy, "w": ww, "exif_ignored": exif_ignored}


def _identity(x):
    return x


def logits_of(p):
    """log(p / (1 - p)) with p clamped to [1e-6, 1 - 1e-6] (the offsets act on these)."""
    import torch

    q = p.float().clamp(1e-6, 1 - 1e-6)
    return torch.log(q) - torch.log1p(-q)


def measure_image(corr: Corrector, sample: Dict, configs: List[Dict], device) -> Dict:
    """Confusion matrices (whole, left part) and sampled logits of one image for every configuration."""
    import torch

    inp = {"image": torch.from_numpy(sample["image"]).to(device), "height": int(sample["H"]), "width": int(sample["W"])}
    gt = torch.from_numpy(sample["label"].astype(np.int64)).to(device)
    valid = gt != IGNORE
    left = torch.zeros_like(valid)
    left[:, : int(sample["col"])] = True
    ys = torch.from_numpy(sample["ys"]).to(device)
    xs = torch.from_numpy(sample["xs"]).to(device)
    conf = np.zeros((len(configs), C19, C19), np.int64)
    conf_l = np.zeros_like(conf)
    scores = np.zeros((len(ys), len(configs), C19), np.float16)
    corr.forget()
    for j, c in enumerate(configs):
        p = corr.probs(inp, c, image_key=sample["index"])
        if tuple(p.shape[-2:]) != tuple(gt.shape):
            raise RuntimeError(f"uscita {tuple(p.shape)} ed etichetta {tuple(gt.shape)} di forma diversa")
        pred = p.argmax(0)
        idx = gt * C19 + pred
        conf[j] = torch.bincount(idx[valid], minlength=C19 * C19).view(C19, C19).cpu().numpy()
        conf_l[j] = torch.bincount(idx[valid & left], minlength=C19 * C19).view(C19, C19).cpu().numpy()
        if len(ys):
            scores[:, j, :] = logits_of(p[:, ys, xs]).t().cpu().numpy().astype(np.float16)
        del p, pred, idx
    corr.forget()
    return {"conf": conf, "conf_left": conf_l, "scores": scores}


# ------------------------------------------------------------------ code check (before any measurement)
def code_check(corr: Corrector, samples: Sequence[Dict], configs: List[Dict], device, tol: float = 1e-6) -> Dict:
    """On real images: (1) base through the corrector == untouched official call; (2) the image-feature memo
    changes nothing; (3) weights restored exactly after a trip to the smallest alpha; (4) alpha changes the output."""
    import torch

    by_name = {c["name"]: c for c in configs}
    other_t = next((c for c in configs if c["alpha"] == 1.0 and c["name"] != "base"), None)
    low = min(configs, key=lambda c: c["alpha"])
    rows = []
    for s in samples:
        inp = {"image": torch.from_numpy(s["image"]).to(device), "height": int(s["H"]), "width": int(s["W"])}
        ref = corr.official_probs(inp)
        corr.forget()
        b1 = corr.probs(inp, by_name["base"], image_key=("check", s["index"]))
        r = {"base_vs_official": float((b1 - ref).abs().max())}
        if other_t is not None:
            t_memo = corr.probs(inp, other_t, image_key=("check", s["index"]))          # memo hit
            corr.forget()
            t_fresh = corr.probs(inp, other_t, image_key=None)
            r["memo"] = float((t_memo - t_fresh).abs().max())
        lo = corr.probs(inp, low, image_key=None)
        r["alpha_effect"] = float((lo - ref).abs().max())
        b2 = corr.probs(inp, by_name["base"], image_key=None)
        r["restore"] = float((b2 - ref).abs().max())
        corr.forget()
        rows.append(r)
    worst = {k: max(r.get(k, 0.0) for r in rows) for k in ("base_vs_official", "memo", "restore")}
    ok = all(v <= tol for v in worst.values()) and min(r["alpha_effect"] for r in rows) > 0
    return {"ok": bool(ok), "tolerance": tol, "worst": worst,
            "alpha_effect_min": min(r["alpha_effect"] for r in rows), "rows": rows}


# ------------------------------------------------------------------ chunks on disk
def chunk_path(out: str, dom: str, k: int) -> Path:
    return Path(out) / "misure" / dom / f"blocco_{k:04d}.npz"


def save_chunk(path: Path, ids: List[str], res: List[Dict], meta: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n_s = [len(r["y"]) for r in res]
    tmp = path.with_name(path.stem + ".part.npz")
    np.savez_compressed(
        tmp, ids=np.array(ids), conf=np.stack([r["conf"] for r in res]), conf_left=np.stack([r["conf_left"] for r in res]),
        s_img=np.repeat(np.array([r["index"] for r in res], np.int32), n_s),
        s_y=np.concatenate([r["y"] for r in res]) if res else np.zeros(0, np.uint8),
        s_w=np.concatenate([r["w"] for r in res]) if res else np.zeros(0, np.float32),
        s_scores=np.concatenate([r["scores"] for r in res]) if res else np.zeros((0, 0, C19), np.float16),
        meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def chunk_meta_ok(path: Path, meta: Dict) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            m = json.loads(str(z["meta"]))
        return all(m.get(k) == meta.get(k) for k in ("domain_hash", "configs", "sample_per_class"))
    except Exception:
        return False


def measure_domain(corr: Corrector, items: List[Dict], dom: str, data_root: str, out: str, configs: List[Dict],
                   info: Dict, meta: Dict, k: int, chunk: int = 50, workers: int = 4, device="cuda",
                   log=print, max_images: Optional[int] = None) -> Dict:
    """Measure one domain in chunks of `chunk` images (resumable: complete chunks are skipped)."""
    import torch

    n = len(items) if max_images is None else min(len(items), max_images)
    todo = [ci for ci in range((n + chunk - 1) // chunk) if not chunk_meta_ok(chunk_path(out, dom, ci), meta)]
    if not todo:
        log(f"  {dom}: già misurato ({n} immagini)")
        return {"images": n, "done": 0, "seconds": 0.0}
    ds = DomainImages(items, data_root, info["min_size_test"], info["max_size_test"], k)
    t0, done = time.time(), 0
    for ci in todo:
        idx = list(range(ci * chunk, min(n, (ci + 1) * chunk)))
        sub = torch.utils.data.Subset(ds, idx)
        dl = torch.utils.data.DataLoader(sub, batch_size=None, shuffle=False, num_workers=workers,
                                         collate_fn=_identity, prefetch_factor=2 if workers > 0 else None)
        res, ids = [], []
        for s in dl:
            if "error" in s:
                raise RuntimeError(f"{items[s['index']]['id']}: {s['error']}")
            r = measure_image(corr, s, configs, device)
            r.update(index=s["index"], y=s["y"], w=s["w"])
            res.append(r); ids.append(items[s["index"]]["id"])
            done += 1
        save_chunk(chunk_path(out, dom, ci), ids, res, meta)
        el = time.time() - t0
        left = sum(len(range(c * chunk, min(n, (c + 1) * chunk))) for c in todo[todo.index(ci) + 1:])
        log(f"  {dom}: blocco {ci + 1}/{(n + chunk - 1) // chunk} · {el / max(done, 1):.2f} s/immagine · "
            f"mancano circa {left * el / max(done, 1) / 60:.0f} min per {dom}")
    return {"images": n, "done": done, "seconds": time.time() - t0}


def load_domain(out: str, dom: str, meta: Dict) -> Dict:
    """All chunks of a domain, concatenated (sample image indices stay global to the domain)."""
    d = Path(out) / "misure" / dom
    files = sorted(d.glob("blocco_*.npz"))
    files = [f for f in files if not f.name.endswith(".part.npz")]
    if not files:
        raise FileNotFoundError(f"nessuna misura per {dom} in {d}")
    parts = {k: [] for k in ("ids", "conf", "conf_left", "s_img", "s_y", "s_w", "s_scores")}
    for f in files:
        if not chunk_meta_ok(f, meta):
            raise RuntimeError(f"{f} è stato misurato con impostazioni diverse")
        with np.load(f, allow_pickle=False) as z:
            for k in parts:
                parts[k].append(z[k])
    return {k: np.concatenate(v) for k, v in parts.items()}
