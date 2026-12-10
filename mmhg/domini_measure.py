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

Add-on of 10 December (per-class text, proposed by the per-class thread; `extra_list`): text experts, i.e. ONLY the
text-tower tensors that training changed at theta_pre + lambda (theta_ft - theta_pre), image side as released; two
fixed priors (seen classes from the base, never-annotated classes from the expert at a fixed lambda). They are
embedding swaps at alpha 1, so they reuse the image features. Per image we also keep label-free statistics of the
base and of every text expert (pixels predicted per class, sum of their normalized entropy). A second pass
(`measure_mix`) applies to each half the per-class mix chosen without labels on the other half.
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


def extra_list(tp: Optional[Dict]) -> List[Dict]:
    """Configurations of the per-class text add-on (empty when it is off): text experts, then fixed priors."""
    if not tp or not tp.get("attivo"):
        return []
    seen = [int(c) for c in tp["classi_viste"]]
    out = []
    for lam in (float(x) for x in tp["lambdas"]):
        if lam == 1.0:
            continue
        out.append({"name": f"l{lam:g}", "alpha": 1.0, "templates": "multi_domain", "text_lambda": lam})
    for name, lam in tp.get("regole_fisse", {}).items():
        out.append({"name": str(name), "alpha": 1.0, "templates": "multi_domain", "prior": float(lam), "seen": seen})
    return out


def expert_names(extra: Sequence[Dict]) -> List[str]:
    """Candidates of the per-class choice: the base first, then the text experts in their order."""
    return ["base"] + [c["name"] for c in extra if "text_lambda" in c]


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
        self.text_names = [n for n in self.params if n.startswith("text.")]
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
            if "text_lambda" in c or "prior" in c:
                continue
            self.set_alpha(c["alpha"])
            self.pr.cache.clear()
            with torch.no_grad():
                e = self.pr.get_text_embeds(self.pr.test_class_texts, self.templates[c["templates"]],
                                            self.pr.clip_model, None, cache_key="__domini__")
            self.emb[c["name"]] = e.detach().clone()
            self.pr.cache.clear()
        self.set_alpha(1.0)
        at = {}
        for c in self.configs:
            if "text_lambda" in c:
                at[float(c["text_lambda"])] = self.emb[c["name"]] = self.text_embeds_at(c["text_lambda"])
        for c in self.configs:
            if "prior" in c:
                lam = float(c["prior"])
                if lam not in at:
                    at[lam] = self.text_embeds_at(lam)
                seen = {int(k) for k in c["seen"]}
                base = self.emb["base"]
                self.emb[c["name"]] = torch.stack([base[k] if k in seen else at[lam][k] for k in range(base.shape[0])])

    def text_embeds_at(self, lam: float):
        """[N, P, D] class embeddings (official templates) with ONLY the changed text tensors at
        theta_pre + lam (theta_ft - theta_pre); image side untouched. Weights restored exactly afterwards."""
        import torch

        if self.alpha != 1.0:
            raise RuntimeError("text experts are defined on the released image side (alpha 1)")
        lam = float(lam)
        try:
            with torch.no_grad():
                for n in self.text_names:
                    w = self.ft[n] if lam == 1.0 else self.pre[n] if lam == 0.0 else torch.lerp(self.pre[n], self.ft[n], lam)
                    self.params[n].copy_(w)
                self.pr.cache.clear()
                e = self.pr.get_text_embeds(self.pr.test_class_texts, self.templates["multi_domain"],
                                            self.pr.clip_model, None, cache_key="__domini_testo__")
                return e.detach().clone()
        finally:
            with torch.no_grad():
                for n in self.text_names:
                    self.params[n].copy_(self.ft[n])
            self.pr.cache.clear()

    def weights_are_released(self) -> bool:
        import torch

        return self.alpha == 1.0 and all(torch.equal(self.params[n].detach(), self.ft[n]) for n in self.params)

    def mix_embedding(self, assign: Sequence[int], experts: Sequence[str]):
        """Per-class mix: class c takes its embedding from experts[assign[c]] (one set of embeddings, one pass)."""
        import torch

        return torch.stack([self.emb[experts[int(a)]][c] for c, a in enumerate(assign)])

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


def class_stats(p, rows: int = 256) -> np.ndarray:
    """Label-free statistics of the probabilities p [C, H, W], as the per-class thread's class_stats: [2, C] float64
    = pixels predicted as c; sum over them of the normalized entropy of p / sum(p) (0..1). In blocks of rows."""
    import math
    import torch

    C = p.shape[0]
    n = torch.zeros(C, dtype=torch.float64, device=p.device)
    e = torch.zeros(C, dtype=torch.float64, device=p.device)
    for r0 in range(0, p.shape[1], rows):
        q = p[:, r0:r0 + rows].float()
        pred = q.argmax(0).flatten()
        q = q / q.sum(0, keepdim=True).clamp_min(1e-12)
        ent = (-(q * q.clamp_min(1e-12).log()).sum(0) / math.log(C)).flatten().double()
        n += torch.bincount(pred, minlength=C).double()
        e.index_add_(0, pred, ent)
    return torch.stack([n, e]).cpu().numpy()


def measure_image(corr: Corrector, sample: Dict, configs: List[Dict], device, extra: Sequence[Dict] = ()) -> Dict:
    """Confusion matrices (whole, left part) and sampled logits of one image for every configuration; for the
    add-on configurations (`extra`) the whole-image confusion; label-free statistics of the base and text experts."""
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
    conf_x = np.zeros((len(extra), C19, C19), np.int64)
    experts = [j for j, c in enumerate(extra) if "text_lambda" in c]
    stats = np.zeros((1 + len(experts), 2, C19), np.float64)
    # memo-friendly order: the gate's alpha-1 configurations, the add-on (alpha 1), then the other alphas
    order = ([("g", j) for j, c in enumerate(configs) if c["alpha"] == 1.0] + [("x", j) for j in range(len(extra))]
             + [("g", j) for j, c in enumerate(configs) if c["alpha"] != 1.0])
    corr.forget()
    for kind, j in order:
        c = configs[j] if kind == "g" else extra[j]
        p = corr.probs(inp, c, image_key=sample["index"])
        if tuple(p.shape[-2:]) != tuple(gt.shape):
            raise RuntimeError(f"uscita {tuple(p.shape)} ed etichetta {tuple(gt.shape)} di forma diversa")
        pred = p.argmax(0)
        idx = gt * C19 + pred
        whole = torch.bincount(idx[valid], minlength=C19 * C19).view(C19, C19).cpu().numpy()
        if kind == "g":
            conf[j] = whole
            conf_l[j] = torch.bincount(idx[valid & left], minlength=C19 * C19).view(C19, C19).cpu().numpy()
            if len(ys):
                scores[:, j, :] = logits_of(p[:, ys, xs]).t().cpu().numpy().astype(np.float16)
            if c["name"] == "base":
                stats[0] = class_stats(p)
        else:
            conf_x[j] = whole
            if j in experts:
                stats[1 + experts.index(j)] = class_stats(p)
        del p, pred, idx
    corr.forget()
    return {"conf": conf, "conf_left": conf_l, "scores": scores, "conf_x": conf_x, "stats": stats}


# ------------------------------------------------------------------ code check (before any measurement)
def code_check(corr: Corrector, samples: Sequence[Dict], configs: List[Dict], device, tol: float = 1e-4,
               extra: Sequence[Dict] = (), emb_tol: float = 1e-5) -> Dict:
    """On real images: (1) base through the corrector == untouched official call; (2) the image-feature memo
    changes nothing; (3) weights restored exactly after a trip to the smallest alpha; (4) alpha changes the output.
    Add-on: (5) text embeddings at lambda 1 == the base's; (6) all weights back to the released ones after the text
    experts; (7) a per-class mix taking every class from the base == the base; (8) the text experts change the output.
    Tolerances: GPU matrix products need not repeat bit for bit (1e-4 on probabilities, 1e-5 on embeddings);
    a real error (wrong weights, text or features) moves probabilities by far more."""
    import torch

    by_name = {c["name"]: c for c in configs}
    other_t = next((c for c in configs if c["alpha"] == 1.0 and c["name"] != "base"), None)
    low = min(configs, key=lambda c: c["alpha"])
    experts = [c for c in extra if "text_lambda" in c]
    names_x = expert_names(extra)
    if experts:
        text_l1 = float((corr.text_embeds_at(1.0).float() - corr.emb["base"].float()).abs().max())
        restored = corr.weights_are_released()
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
        if experts:
            key = ("check-x", s["index"])
            corr.forget()
            b3 = corr.probs(inp, by_name["base"], image_key=key)
            corr.emb["__mix_identity__"] = corr.mix_embedding([0] * C19, names_x)
            m = corr.probs(inp, {"name": "__mix_identity__", "alpha": 1.0, "templates": "multi_domain"}, image_key=key)
            r["mix_identity"] = float((m - b3).abs().max())
            lo_t = corr.probs(inp, min(experts, key=lambda c: c["text_lambda"]), image_key=key)
            r["text_effect"] = float((lo_t - b3).abs().max())
            corr.emb.pop("__mix_identity__", None)
        corr.forget()
        rows.append(r)
    keys = ("base_vs_official", "memo", "restore") + (("mix_identity",) if experts else ())
    worst = {k: max(r.get(k, 0.0) for r in rows) for k in keys}
    ok = all(v <= tol for v in worst.values()) and min(r["alpha_effect"] for r in rows) > tol
    out = {"tolerance": tol, "worst": worst, "alpha_effect_min": min(r["alpha_effect"] for r in rows), "rows": rows}
    if experts:
        out["text_lambda1_embedding"] = text_l1
        out["text_restored"] = restored
        out["text_effect_min"] = min(r["text_effect"] for r in rows)
        ok = ok and text_l1 <= emb_tol and restored and out["text_effect_min"] > tol
    out["ok"] = bool(ok)
    return out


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
        conf_x=np.stack([r["conf_x"] for r in res]), stats=np.stack([r["stats"] for r in res]),
        meta=np.array(json.dumps(meta)))
    os.replace(tmp, path)


def chunk_meta_ok(path: Path, meta: Dict) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            m = json.loads(str(z["meta"]))
        return all(m.get(k) == meta.get(k) for k in ("domain_hash", "configs", "sample_per_class", "extra"))
    except Exception:
        return False


def measure_domain(corr: Corrector, items: List[Dict], dom: str, data_root: str, out: str, configs: List[Dict],
                   info: Dict, meta: Dict, k: int, chunk: int = 50, workers: int = 4, device="cuda",
                   log=print, max_images: Optional[int] = None, extra: Sequence[Dict] = ()) -> Dict:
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
            r = measure_image(corr, s, configs, device, extra)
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


def load_light(out: str, dom: str, meta: Dict) -> Dict:
    """ids, base confusion, add-on confusions and statistics of a domain, without the sampled logits."""
    d = Path(out) / "misure" / dom
    files = [f for f in sorted(d.glob("blocco_*.npz")) if not f.name.endswith(".part.npz")]
    if not files:
        raise FileNotFoundError(f"nessuna misura per {dom} in {d}")
    parts = {k: [] for k in ("ids", "conf0", "conf_x", "stats")}
    for f in files:
        if not chunk_meta_ok(f, meta):
            raise RuntimeError(f"{f} è stato misurato con impostazioni diverse")
        with np.load(f, allow_pickle=False) as z:
            parts["ids"].append(z["ids"]); parts["conf0"].append(z["conf"][:, 0])
            parts["conf_x"].append(z["conf_x"]); parts["stats"].append(z["stats"])
    return {k: np.concatenate(v) for k, v in parts.items()}


# ------------------------------------------------------------------ add-on, second pass: the chosen mixes
def mix_path(out: str, dom: str, k: int) -> Path:
    return Path(out) / "misure" / dom / f"misto_{k:04d}.npz"


def mix_meta_ok(path: Path, meta: Dict) -> bool:
    try:
        with np.load(path, allow_pickle=False) as z:
            m = json.loads(str(z["meta"]))
        return all(m.get(k) == meta.get(k) for k in ("domain_hash", "extra", "assign_hash"))
    except Exception:
        return False


def measure_mix(corr: Corrector, items: List[Dict], dom: str, data_root: str, out: str, mix_by_half: Dict,
                half_key: str, info: Dict, meta: Dict, k: int, chunk: int = 50, workers: int = 4, device="cuda",
                log=print, max_images: Optional[int] = None) -> Dict:
    """Whole-image confusion of every image with the per-class mix chosen on the OTHER half (mix_by_half[h] is the
    embedding applied to the images of half h). One forward pass per image; resumable like measure_domain."""
    import torch

    for h, E in mix_by_half.items():
        corr.emb[f"__mix_{h}__"] = E
    n = len(items) if max_images is None else min(len(items), max_images)
    todo = [ci for ci in range((n + chunk - 1) // chunk) if not mix_meta_ok(mix_path(out, dom, ci), meta)]
    if not todo:
        log(f"  {dom}: miscela per classe già misurata ({n} immagini)")
        return {"images": n, "done": 0}
    ds = DomainImages(items, data_root, info["min_size_test"], info["max_size_test"], 1)
    t0, done = time.time(), 0
    for ci in todo:
        idx = list(range(ci * chunk, min(n, (ci + 1) * chunk)))
        dl = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx), batch_size=None, shuffle=False,
                                         num_workers=workers, collate_fn=_identity,
                                         prefetch_factor=2 if workers > 0 else None)
        ids, confs = [], []
        for s in dl:
            if "error" in s:
                raise RuntimeError(f"{items[s['index']]['id']}: {s['error']}")
            h = items[s["index"]]["halves"][half_key]
            inp = {"image": torch.from_numpy(s["image"]).to(device), "height": int(s["H"]), "width": int(s["W"])}
            gt = torch.from_numpy(s["label"].astype(np.int64)).to(device)
            corr.forget()
            p = corr.probs(inp, {"name": f"__mix_{h}__", "alpha": 1.0, "templates": "multi_domain"}, image_key=None)
            pred = p.argmax(0)
            v = gt != IGNORE
            confs.append(torch.bincount((gt * C19 + pred)[v], minlength=C19 * C19).view(C19, C19).cpu().numpy())
            ids.append(items[s["index"]]["id"])
            done += 1
            del p, pred
        path = mix_path(out, dom, ci)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.stem + ".part.npz")
        np.savez_compressed(tmp, ids=np.array(ids), conf_mix=np.stack(confs), meta=np.array(json.dumps(meta)))
        os.replace(tmp, path)
        el = time.time() - t0
        left = sum(len(range(c * chunk, min(n, (c + 1) * chunk))) for c in todo[todo.index(ci) + 1:])
        log(f"  {dom}: miscela, blocco {ci + 1}/{(n + chunk - 1) // chunk} · {el / max(done, 1):.2f} s/immagine · "
            f"mancano circa {left * el / max(done, 1) / 60:.0f} min")
    return {"images": n, "done": done}


def load_mix(out: str, dom: str, meta: Dict) -> Dict:
    d = Path(out) / "misure" / dom
    files = [f for f in sorted(d.glob("misto_*.npz")) if not f.name.endswith(".part.npz")]
    if not files:
        raise FileNotFoundError(f"nessuna miscela misurata per {dom} in {d}")
    ids, conf = [], []
    for f in files:
        if not mix_meta_ok(f, meta):
            raise RuntimeError(f"{f}: miscela misurata con altre scelte o impostazioni")
        with np.load(f, allow_pickle=False) as z:
            ids.append(z["ids"]); conf.append(z["conf_mix"])
    return {"ids": np.concatenate(ids), "conf_mix": np.concatenate(conf)}
