"""Bridge between MMHG and the official S²-Corr code (commit eb5802df).

NOT executed in the development container (no GPU, no Detectron2, no data).
Every function here must pass `scripts/run.py e0` on the GPU machine before any
result is trusted. Points verified by reading the code:

* EVA attention reads `q_proj.weight` / `v_proj.weight` through F.linear, so
  LoRA is installed as a weight parametrization (see adapters.py).
* Official trainable visual params are exactly blocks.*.attn.q_proj / v_proj
  (S2Corr.frozen_backbone); our LoRA targets the same projections.
* Text-embedding cache (`predictor.cache`) is keyed "default"/"alias_i", not by
  vocabulary: changing vocabulary in the same process silently reuses stale
  embeddings. `set_vocabulary` always clears it.
* gtFine_7 built by `_ensure_gt7_from_gt19` keeps Cityscapes trainIds
  (0,1,2,8,10,11,13) while the training vocabulary has 7 entries; the loss does
  one_hot(num_classes=7). We remap explicitly to 0..6 (`prepare_cs7_labels`).
  Whether the official script crashes or the authors used a different gtFine_7
  must be checked in E0 (first training step).
* Hard-coded dataset roots (/data/zd/...) are registered lazily at import; we
  register our own dataset names from the frozen manifest instead.
"""
from __future__ import annotations

import os
import sys
import zlib
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from .adapters import AdapterBank
from .manifest import CS7_TRAIN_IDS, CS19_NAMES
from . import transforms as TF

CS7_LUT = np.full(256, 255, np.uint8)
for _new, _old in enumerate(CS7_TRAIN_IDS):
    CS7_LUT[_old] = _new


# ------------------------------------------------------------------ labels / data
def prepare_cs7_labels(manifest: Dict, cityscapes_root: str, out_root: str) -> int:
    """Write 0..6 / 255 label PNGs for every manifest image. Returns count."""
    from PIL import Image

    n = 0
    for split in ("T", "R", "V"):
        for iid in manifest["splits"][split]:
            src = _gt19_path(cityscapes_root, iid)
            dst = Path(out_root) / f"{iid}_cs7.png"
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(CS7_LUT[np.array(Image.open(src), dtype=np.uint8)]).save(dst)
            n += 1
    return n


# Cityscapes val (the preregistration's verification set): three cities that never appear in train
CS_VAL_CITIES = ("frankfurt", "lindau", "munster")


def cs_split_of(iid: str) -> str:
    return "val" if iid.split("/")[0] in CS_VAL_CITIES else "train"


def _gt19_path(root: str, iid: str) -> str:
    city, stem = iid.split("/")
    split = cs_split_of(iid)
    for d in ("gtFine_19", "gtFine"):
        p = Path(root) / d / split / city / f"{stem}_gtFine_labelTrainIds.png"
        if p.exists():
            return str(p)
    raise FileNotFoundError(iid)


def image_path(root: str, iid: str) -> str:
    city, stem = iid.split("/")
    return str(Path(root) / "leftImg8bit" / cs_split_of(iid) / city / f"{stem}_leftImg8bit.png")


def verification_roots(cityscapes_root: str) -> List[str]:
    """Folders that hold Cityscapes val: no development step may open them (guard)."""
    r = Path(cityscapes_root)
    return [str(r / "leftImg8bit" / "val"), str(r / "gtFine" / "val"), str(r / "gtFine_19" / "val")]


def load_pair_cs7_direct(cs_root: str, iid: str):
    """Image and 7-class label (0..6 / 255) computed in memory from the 19-class trainIds
    (verification: no label file is written for Cityscapes val)."""
    from PIL import Image

    img = np.array(Image.open(image_path(cs_root, iid)).convert("RGB"))
    lab = CS7_LUT[np.array(Image.open(_gt19_path(cs_root, iid)), dtype=np.uint8)]
    return img, lab


def load_pair(cs_root: str, lab_root: str, iid: str):
    from PIL import Image

    img = np.array(Image.open(image_path(cs_root, iid)).convert("RGB"))
    lab = np.array(Image.open(Path(lab_root) / f"{iid}_cs7.png"), dtype=np.uint8)
    return img, lab


def trainid_lut(class_names: Sequence[str]) -> np.ndarray:
    """LUT from Cityscapes trainIds (0..18, 255) to the indices of `class_names`; names that the
    vocabulary does not contain become 255 (ignored). Used only by the open-vocabulary diagnostic."""
    norm = [str(n).strip().lower() for n in class_names]
    lut = np.full(256, 255, np.uint8)
    for tid, name in enumerate(CS19_NAMES):
        if name in norm:
            lut[tid] = norm.index(name)
    return lut


def load_pair_vocab(cs_root: str, iid: str, lut: np.ndarray):
    """Image and its Cityscapes annotation re-indexed with `trainid_lut` (evaluation only)."""
    from PIL import Image

    img = np.array(Image.open(image_path(cs_root, iid)).convert("RGB"))
    lab = lut[np.array(Image.open(_gt19_path(cs_root, iid)), dtype=np.uint8)]
    return img, lab


def register_manifest_split(name: str, manifest: Dict, split: str, cs_root: str, lab_root: str, class_json: str):
    from detectron2.data import DatasetCatalog, MetadataCatalog
    import json

    ids = list(manifest["splits"][split])
    DatasetCatalog.register(name, lambda: [{"file_name": image_path(cs_root, i),
                                            "sem_seg_file_name": str(Path(lab_root) / f"{i}_cs7.png"),
                                            "image_id": i} for i in ids])
    with open(class_json) as f:
        names = json.load(f)
    MetadataCatalog.get(name).set(stuff_classes=names, evaluator_type="sem_seg", ignore_label=255)


# ------------------------------------------------------------------ model
def add_repo_to_path(repo_root: str):
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)


def build_model(repo_root: str, config: str, weights: str, opts: Sequence[str] = (), device: str = "cuda"):
    """Build S2Corr from a config and load `weights` BEFORE any adapter install."""
    add_repo_to_path(repo_root)
    cwd = os.getcwd()
    os.chdir(repo_root)  # class json paths in configs are relative to the repo
    try:
        import train_net  # noqa: registers datasets, configs
        from detectron2.checkpoint import DetectionCheckpointer
        from detectron2.engine import default_argument_parser

        args = default_argument_parser().parse_args(["--config-file", config, "--eval-only", *opts])
        cfg = train_net.setup(args)
        model = train_net.Trainer.build_model(cfg)
        DetectionCheckpointer(model).load(weights)
    finally:
        os.chdir(cwd)
    return model.to(device).eval(), cfg


def predictor_of(model):
    return model.sem_seg_head.predictor


def set_vocabulary(model, class_names: List[str]):
    """Set test vocabulary and invalidate the text-embedding cache."""
    pr = predictor_of(model)
    pr.test_class_texts = pr.normalize_class_texts(class_names)
    pr.cache.clear()


def install_lora(model, candidates: List[str], rank: int = 4, alpha: float = 4.0) -> AdapterBank:
    bank = AdapterBank(model, candidates, rank=rank, alpha=alpha)
    names = bank.install(freeze_all=True)
    expected = 2 * len(predictor_of(model).clip_model.visual.blocks)
    if len(names) != expected:
        raise RuntimeError(f"LoRA installed on {len(names)} projections, expected {expected}: {names[:4]}...")
    return bank


# ------------------------------------------------------------------ train one candidate
def _family_salt(family: str) -> int:
    return zlib.crc32(family.encode()) & 0x7FFFFFFF


class TrainSamples(torch.utils.data.Dataset):
    """Sample k of a candidate's training stream.

    The image sequence and the crop/flip of sample k depend only on
    `sampler_seed` (identical for every candidate: same images, same crops);
    the transformation parameters depend on (candidate seed, family, k).
    Deterministic regardless of DataLoader worker scheduling.
    """

    def __init__(self, order: List[str], cs_root: str, lab_root: str, family: str, seed: int,
                 sampler_seed: int, crop: int, short_choices, max_size: int = 1024):
        self.order, self.cs_root, self.lab_root = list(order), cs_root, lab_root
        self.family, self.seed, self.sampler_seed = family, int(seed), int(sampler_seed)
        self.crop, self.short_choices, self.max_size = crop, tuple(short_choices), max_size

    def __len__(self):
        return len(self.order)

    def __getitem__(self, k):
        img, lab = load_pair(self.cs_root, self.lab_root, self.order[k])
        crop_rng = np.random.default_rng([self.sampler_seed, k, 1])
        aug_rng = np.random.default_rng([self.seed, k, _family_salt(self.family)])
        img, lab = _random_resize_crop(img, lab, crop_rng, self.crop, self.short_choices, self.max_size)
        fam = self.family
        if fam == "mix":
            fam = TF.DEV_FAMILIES[int(aug_rng.integers(len(TF.DEV_FAMILIES)))]
        img, lab, _ = TF.transform(fam, img, lab, aug_rng, "train")
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float(),
                torch.from_numpy(lab.astype(np.int64)))


def training_order(ids: List[str], steps: int, batch: int, sampler_seed: int) -> List[str]:
    rng = np.random.default_rng(sampler_seed)
    return [str(x) for x in rng.choice(sorted(ids), size=steps * batch, replace=True)]


@contextmanager
def frozen_text_cache(model):
    """Memoise text embeddings while the text tower is frozen (LoRA training).

    The official predictor recomputes them at every training step; with frozen
    text weights the result is identical, so caching only saves time.
    """
    pr = getattr(getattr(model, "sem_seg_head", None), "predictor", None)
    if pr is None or not hasattr(pr, "get_text_embeds"):   # not an S2Corr model (e.g. smoke-test toy)
        yield
        return
    trainable_text = [n for n, p in pr.clip_model.named_parameters() if p.requires_grad and not n.startswith("visual.")]
    if trainable_text:
        raise RuntimeError(f"text tower not frozen: {trainable_text[:3]}")
    orig = pr.get_text_embeds
    memo = {}

    def cached(classnames, templates, clip_model, prompt=None, cache_key="default"):
        if prompt is not None:
            return orig(classnames, templates, clip_model, prompt, cache_key)
        key = (tuple(str(c) for c in classnames), tuple(templates))
        if key not in memo:
            with torch.no_grad():
                memo[key] = orig(classnames, templates, clip_model, prompt, cache_key)
        return memo[key]

    pr.get_text_embeds = cached
    try:
        yield
    finally:
        del pr.get_text_embeds   # back to the class method


def train_candidate(model, bank: AdapterBank, cid: str, family: str, seed: int, ids: List[str],
                    cs_root: str, lab_root: str, steps: int = 2000, batch: int = 4, lr: float = 2e-4,
                    crop: int = 512, sampler_seed: int = 0, log_every: int = 50,
                    short_choices=(512, 768), max_size: int = 1024, num_workers: Optional[int] = None):
    """Same steps, same image sequence and crops (sampler_seed) for every candidate;
    only the transformation family/seed differ. Common pipeline: resize shortest
    edge (512/768) + random crop 512 + flip, as the official mapper, without
    ColorAugSSD (it would overlap with the photometric family)."""
    params = bank.trainable(cid)
    bank.activate(cid)
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ds = TrainSamples(training_order(ids, steps, batch, sampler_seed), cs_root, lab_root, family, seed,
                      sampler_seed, crop, short_choices, max_size)
    nw = default_workers() if num_workers is None else num_workers
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=False, num_workers=nw,
                                     collate_fn=lambda b: b, pin_memory=torch.cuda.is_available(),
                                     **({"prefetch_factor": 4, "persistent_workers": False} if nw > 0 else {}))
    dev = next(model.parameters()).device
    losses = []
    model.train()
    try:
        with frozen_text_cache(model):
            for step, samples in enumerate(dl):
                batch_inputs = [{"image": im.to(dev, non_blocking=True), "sem_seg": lb.to(dev, non_blocking=True)}
                                for im, lb in samples]
                loss = model(batch_inputs)["loss_sem_seg"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step} for candidate {cid}")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step(); sched.step()
                losses.append(float(loss))
                if log_every and step % log_every == 0:
                    print(f"[{cid}/{family}] step {step}/{steps} loss {np.mean(losses[-log_every:]):.4f}", flush=True)
    finally:
        model.eval()
        bank.activate(None)
    if len(losses) != steps:
        raise RuntimeError(f"expected {steps} steps, ran {len(losses)}")
    return losses


def default_workers() -> int:
    return max(0, min(8, (os.cpu_count() or 1) - 1))


def resize_shortest_edge_shape(h: int, w: int, short: int, max_size: int):
    """detectron2 ResizeShortestEdge.get_output_shape (same rounding)."""
    scale = short / min(h, w)
    newh, neww = (short, scale * w) if h < w else (scale * h, short)
    if max(newh, neww) > max_size:
        s2 = max_size / max(newh, neww)
        newh, neww = newh * s2, neww * s2
    return int(newh + 0.5), int(neww + 0.5)


def _random_resize_crop(img, lab, rng, crop, short_choices=(512, 768), max_size: int = 1024):
    """Official train augmentation minus ColorAugSSD: ResizeShortestEdge((512, 768),
    max_size=1024, 'choice') + random 512 crop + horizontal flip, PIL resampling as
    detectron2's ResizeTransform (BILINEAR image, NEAREST label).
    NB: for 2048x1024 Cityscapes frames max_size caps both choices to 1024x512."""
    from PIL import Image

    short = int(rng.choice(list(short_choices)))
    H, W = lab.shape
    h, w = resize_shortest_edge_shape(H, W, short, max_size)
    img = np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))
    lab = np.asarray(Image.fromarray(lab).resize((w, h), Image.NEAREST))
    ch, cw = min(crop, h), min(crop, w)
    y, x = int(rng.integers(0, h - ch + 1)), int(rng.integers(0, w - cw + 1))
    img, lab = img[y:y + ch, x:x + cw], lab[y:y + ch, x:x + cw]
    if rng.random() < 0.5:
        img, lab = img[:, ::-1], lab[:, ::-1]
    return np.ascontiguousarray(img), np.ascontiguousarray(lab)


# ------------------------------------------------------------------ inference / probes
def test_resize(img: np.ndarray, min_size: int = 512, max_size: int = 1024) -> np.ndarray:
    """Official test-time ResizeShortestEdge(MIN_SIZE_TEST=512, MAX_SIZE_TEST=1024), PIL bilinear."""
    from PIL import Image

    H, W = img.shape[:2]
    h, w = resize_shortest_edge_shape(H, W, min_size, max_size)
    if (h, w) == (H, W):
        return img
    return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR))


def model_input(img: np.ndarray, device) -> Dict:
    """Detectron2 test input: resized image, original height/width for the output."""
    H, W = img.shape[:2]
    x = test_resize(img)
    return {"image": torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float().to(device),
            "height": H, "width": W}


@torch.no_grad()
def predict_logits(model, img: np.ndarray) -> torch.Tensor:
    dev = next(model.parameters()).device
    return model([model_input(img, dev)])[0]["sem_seg"]


@torch.no_grad()
def predict(model, img: np.ndarray) -> np.ndarray:
    """HxW int64 prediction at the original resolution (argmax over the vocabulary)."""
    return predict_logits(model, img).argmax(0).cpu().numpy().astype(np.int64)


@torch.no_grad()
def fixed_text_embeddings(model, class_names: List[str]) -> torch.Tensor:
    """[T, D] normalised text embeddings of the source vocabulary, computed once."""
    pr = predictor_of(model)
    was = pr.training
    pr.eval()
    emb = pr.get_text_embeds(class_names, pr.prompt_templates, pr.clip_model, None, cache_key="__mmhg_probe__")
    pr.cache.pop("__mmhg_probe__", None)
    pr.train(was)
    emb = emb.mean(1)
    return emb / emb.norm(dim=-1, keepdim=True)


def make_extractor(model, text_emb: torch.Tensor):
    """extract(x) for probes.build_signature. x: [B,3,512,512] float RGB 0-255."""
    clip = predictor_of(model).clip_model

    @torch.no_grad()
    def extract(x: torch.Tensor) -> Dict:
        x = x.to(model.device)
        xc = (x - model.clip_pixel_mean) / model.clip_pixel_std
        xc = torch.nn.functional.interpolate(xc, size=model.clip_resolution, mode="bilinear", align_corners=False)
        model.layers = []
        dense = clip.encode_dense(xc, normalize=True, keep_shape=False, mode="csa")   # [B,N,C]
        l3, l7 = model.layers[0][:, 1:], model.layers[1][:, 1:]
        model.layers = []
        c = torch.einsum("bnc,tc->btn", dense.float(), text_emb.float().to(dense.device))
        return {"h": [dense, l3, l7], "c": c}

    return extract


# ------------------------------------------------------------------ readouts (preregistration of 2026-12-06)
@contextmanager
def exact_fp32():
    """fp32 without TF32 and without the autocast that the official sliding-window inference opens
    around the head (`with torch.cuda.amp.autocast()`): E and J must be computed with the same
    arithmetic (pilot: "eval, fp32 senza TF32")."""
    import contextlib

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.get_float32_matmul_precision(), torch.cuda.amp.autocast)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")

    def _no_autocast(*a, **k):
        return torch.autocast(device_type="cuda", enabled=False) if torch.cuda.is_available() else contextlib.nullcontext()

    _no_autocast.mmhg_exact_fp32 = True      # read by exact_fp32_ok(): the official head's autocast is off
    torch.cuda.amp.autocast = _no_autocast
    try:
        yield
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, prec,
         torch.cuda.amp.autocast) = saved
        torch.set_float32_matmul_precision(prec)


def exact_fp32_settle():
    """Re-apply the exact-fp32 settings inside an `exact_fp32()` block after code that changes them:
    build_model/load_model call torch.set_float32_matmul_precision("high") (TF32 allowed)."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def exact_fp32_ok() -> bool:
    """True inside `exact_fp32()` with its settings in force: matmul and convolutions in full fp32 (no TF32)
    and the official head's autocast switched off. Checked before every readout (`require_exact_fp32`)."""
    return (not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
            and torch.get_float32_matmul_precision() == "highest"
            and bool(getattr(torch.cuda.amp.autocast, "mmhg_exact_fp32", False)))


def require_exact_fp32() -> None:
    """Stop a readout (E, J, central differences) that would not run in full fp32. The preregistration
    fixes "eval, fp32 senza TF32" for every readout: TF32 or fp16 rounding (about 5e-4 relative) would
    swamp E at small alpha and the 1% code check of J. Called by probes._readouts_now."""
    if not exact_fp32_ok():
        raise RuntimeError(
            "readout outside full fp32: matmul TF32 %s, cuDNN TF32 %s, matmul precision %r, official autocast "
            "switched off %s. Readouts must run inside s2corr_bridge.exact_fp32(), with exact_fp32_settle() "
            "after load_model (which sets the precision to 'high' as the official train_net does)."
            % (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
               torch.get_float32_matmul_precision(),
               bool(getattr(torch.cuda.amp.autocast, "mmhg_exact_fp32", False))))


def scores(model, img: np.ndarray, grad: bool = False) -> torch.Tensor:
    """Per-pixel class scores [C, H, W] at the original resolution, the same tensor `predict` takes the
    argmax of. With grad=True the official sliding-window inference is called WITHOUT its
    @torch.no_grad() decorator, so a readout can be differentiated with respect to the weights."""
    dev = next(model.parameters()).device
    inp = [model_input(img, dev)]
    fn = getattr(type(model), "inference_sliding_window", None)
    with torch.set_grad_enabled(grad):
        if fn is not None and not model.training and getattr(model, "sliding_window", False):
            raw = getattr(fn, "__wrapped__", None)
            if grad and raw is None:
                raise RuntimeError("inference_sliding_window has no __wrapped__: cannot remove its no_grad decorator")
            out = (raw if grad else fn)(model, inp)
        else:
            out = model(inp)
    return out[0]["sem_seg"]


def logit(p: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """z = log(p / (1 - p)) from p alone, with 1 - p obtained by subtraction. Where p is close to 1 that
    subtraction keeps little of float32's precision (spacing 6e-8 near 1: 1% of 1 - p at 1 - p = 6e-6), so the
    readouts use `readout_logits` instead; this stays for models without window logits (the CPU stand-in)
    and for the diagnosis of the pilot's code check."""
    p = p.to(torch.promote_types(p.dtype, torch.float32)).clamp(eps, 1 - eps)
    return torch.log(p) - torch.log1p(-p)


# How the readouts compute z (recorded in the pilot and signature files; partial files computed another way
# are recomputed). Introduced on 2026-12-09 after the first real pilot failed its code check.
READOUT = "z = log p - log q, q = 1 - p from sigmoid(-s) of the window logits"


def _window_starts(L: int, K: int, S: int) -> List[int]:
    """The official `_make_starts` of S2Corr.inference_sliding_window."""
    if L <= K:
        return [0]
    starts = list(range(0, L - K + 1, S))
    if starts[-1] != L - K:
        starts.append(L - K)
    return sorted(set(starts))


def _complement_tail(model, logits: torch.Tensor, inp: Dict) -> torch.Tensor:
    """q = 1 - p of the official sliding-window output, computed WITHOUT the subtraction 1 - p.

    The official tail is: bilinear resize of each window's logits s to the window, sigmoid(s), average of the
    overlapping windows on a canvas, resize to the original image (sem_seg_postprocess). The same steps applied
    to sigmoid(-s) = 1 - sigmoid(s) give 1 - p exactly in real arithmetic (every step is linear with weights
    summing to 1), and in float32 they keep full relative precision where p is close to 1."""
    import torch.nn.functional as F
    K = int(model.sw_kernel)
    stride = int(K * (1.0 - float(model.sw_overlap)))
    H, W = (int(v) for v in model.sw_out_res)
    coords = [(y, x) for y in _window_starts(H, K, stride) for x in _window_starts(W, K, stride)]
    if logits.dim() != 4 or logits.shape[0] != len(coords):
        raise RuntimeError(f"window logits of shape {tuple(logits.shape)} do not match the {len(coords)} official windows")
    comp = F.interpolate(logits, size=K, mode="bilinear", align_corners=False).neg().sigmoid()     # [L, C, K, K]
    canvas = torch.zeros(1, comp.size(1), H, W, device=comp.device, dtype=comp.dtype)
    weight = torch.zeros(1, 1, H, W, device=comp.device, dtype=comp.dtype)
    for i, (y, x) in enumerate(coords):
        canvas[:, :, y:y + K, x:x + K] += comp[i:i + 1]
        weight[:, :, y:y + K, x:x + K] += 1
    out = (canvas / weight.clamp_min(1e-6))[:, :, :H, :W]
    size = (int(inp.get("height", H)), int(inp.get("width", W)))
    return F.interpolate(out, size=size, mode="bilinear", align_corners=False)[0]


def readout_logits(model, img: np.ndarray, grad: bool = False, eps: float = 1e-6, with_old: bool = False):
    """z [C, H, W]: the logit of S²-Corr's final per-pixel score p, as every readout (E, J, central differences)
    uses it. z = log max(p, eps) - log max(q, eps) with q = 1 - p computed from the window logits
    (`_complement_tail`): the value of logit(p) clamped at eps, but with full float32 precision for confident
    pixels. With 1 - p by subtraction (float32 spacing near 1 is 6e-8) a pixel with p = 1 - 1e-5 has 1 - p only to
    within about 0.3-1%, so z is off by a few thousandths, and a central difference with eps = 1e-2 divides that
    error by 2 eps = 0.02. The first real pilot failed its code check with the subtraction (2026-12-09).

    p is the official output (the official inference runs unchanged; a hook on the head keeps its window logits)
    and p + q = 1 is checked on every pixel. with_old=True also returns logit(p), 1 - p by subtraction (diagnosis).
    A model without the official sliding-window inference has no window logits: there z = logit(p)."""
    fn = getattr(type(model), "inference_sliding_window", None)
    if fn is None or model.training or not getattr(model, "sliding_window", False):
        z = logit(scores(model, img, grad=grad), eps)
        return (z, z) if with_old else z
    raw = getattr(fn, "__wrapped__", None)
    if grad and raw is None:
        raise RuntimeError("inference_sliding_window has no __wrapped__: cannot remove its no_grad decorator")
    inp = model_input(img, next(model.parameters()).device)
    seen = []
    hook = model.sem_seg_head.register_forward_hook(lambda m, i, o: seen.append(o))
    try:
        with torch.set_grad_enabled(grad):
            p = (raw if grad else fn)(model, [inp])[0]["sem_seg"]
            if len(seen) != 1 or not isinstance(seen[0], torch.Tensor):
                raise RuntimeError(f"the head ran {len(seen)} times in one sliding-window inference (expected once)")
            q = _complement_tail(model, seen[0], inp)
    finally:
        hook.remove()
    gap = float((p.detach().double() + q.detach().double() - 1.0).abs().max())
    if not gap <= 1e-5:
        raise RuntimeError(f"p + (1 - p) differs from 1 by {gap:.2e}: the complement does not follow the official windows")
    z = torch.log(p.clamp_min(eps)) - torch.log(q.clamp_min(eps))
    return (z, logit(p, eps)) if with_old else z


@torch.no_grad()
def pooled_clip_feature(model, img: np.ndarray) -> np.ndarray:
    """Mean over tokens of the base's normalised dense CLIP features of the whole image
    (test resize, then resize to the CLIP resolution): the image part of the selector's context and
    of the CLIP-centroid baseline."""
    clip = predictor_of(model).clip_model
    dev = next(model.parameters()).device
    x = torch.from_numpy(np.ascontiguousarray(test_resize(img).transpose(2, 0, 1))).float()[None].to(dev)
    xc = (x - model.clip_pixel_mean) / model.clip_pixel_std
    xc = torch.nn.functional.interpolate(xc, size=model.clip_resolution, mode="bilinear", align_corners=False)
    model.layers = []
    dense = clip.encode_dense(xc, normalize=True, keep_shape=False, mode="csa")       # [1, N, C]
    model.layers = []
    return dense.float().mean(1)[0].cpu().numpy()


def vocab_stats(p: torch.Tensor) -> np.ndarray:
    """Label-free statistics of the base's scores on the image: share of pixels per predicted class,
    mean of the top normalised score, mean entropy of the normalised scores."""
    p = p.float()
    C = p.shape[0]
    pred = p.argmax(0)
    share = torch.bincount(pred.flatten(), minlength=C).float() / pred.numel()
    q = p / p.sum(0, keepdim=True).clamp_min(1e-12)
    top = q.max(0).values.mean()
    ent = -(q * q.clamp_min(1e-12).log()).sum(0).mean()
    return torch.cat([share, top[None], ent[None]]).cpu().numpy()
