"""Controlled source transformations that differentiate LoRA candidates.

Each family samples parameters from a seeded RNG. Two ranges exist:
  * "train": used to train the candidate LoRA on T;
  * "shift": a disjoint / extrapolated range, used only to build the shifted
    evaluation variant of R and V (source images, never target images).
Images are HxWx3 uint8 RGB numpy arrays; labels are HxW uint8 (255 = ignore).
Only `scale` touches geometry; it resamples labels with nearest neighbour and
pads with 255, so annotations stay valid (verify visually with
`scripts/preview_transforms.py`).

Reserve families (preregistration of 2026-12-06, section 4.1): `haze` (uniform airlight blend,
close to the photometric family) and `jpeg` (low-quality JPEG compression, far from every
development family). Their adapters are trained on T like the others, but they enter ONLY the
verification: never the selector's training or tuning, never R or V queries.
The verification queries use `verification_family`, a fixed hash of the image id over the four
development families plus the two reserve ones.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

Array = np.ndarray


def _clip(x: Array) -> Array:
    return np.clip(x, 0, 255).astype(np.uint8)


def _gauss_kernel(sigma: float) -> Array:
    r = max(1, int(round(3 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _blur(img: Array, sigma: float) -> Array:
    if sigma <= 0:
        return img
    k = _gauss_kernel(sigma)
    x = img.astype(np.float32)
    pad = len(k) // 2
    xp = np.pad(x, ((pad, pad), (0, 0), (0, 0)), mode="reflect")
    x = sum(k[i] * xp[i:i + x.shape[0]] for i in range(len(k)))
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="reflect")
    x = sum(k[i] * xp[:, i:i + img.shape[1]] for i in range(len(k)))
    return _clip(x)


def _photometric(img: Array, p: Dict) -> Array:
    x = img.astype(np.float32) / 255.0
    x = x * p["contrast"] + (1 - p["contrast"]) * x.mean()
    x = x + p["brightness"]
    gray = x.mean(axis=2, keepdims=True)
    x = gray + (x - gray) * p["saturation"]
    x = x * np.array(p["gains"], dtype=np.float32)[None, None]
    x = np.clip(x, 0, 1) ** p["gamma"]
    return _clip(x * 255)


def _resize_nn(a: Array, h: int, w: int) -> Array:
    ys = np.clip((np.arange(h) + 0.5) * a.shape[0] / h - 0.5, 0, a.shape[0] - 1).round().astype(int)
    xs = np.clip((np.arange(w) + 0.5) * a.shape[1] / w - 0.5, 0, a.shape[1] - 1).round().astype(int)
    return a[ys][:, xs]


def _resize_bilinear(img: Array, h: int, w: int) -> Array:
    H, W = img.shape[:2]
    ys = np.clip((np.arange(h) + 0.5) * H / h - 0.5, 0, H - 1)
    xs = np.clip((np.arange(w) + 0.5) * W / w - 0.5, 0, W - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, H - 1), np.minimum(x0 + 1, W - 1)
    wy, wx = (ys - y0)[:, None, None], (xs - x0)[None, :, None]
    f = img.astype(np.float32)
    top = f[y0][:, x0] * (1 - wx) + f[y0][:, x1] * wx
    bot = f[y1][:, x0] * (1 - wx) + f[y1][:, x1] * wx
    return _clip(top * (1 - wy) + bot * wy)


def _scale(img: Array, lab: Array, s: float, oy: float, ox: float) -> Tuple[Array, Array]:
    """Rescale by s, then crop (s>1) or pad with ignore (s<1) back to HxW."""
    H, W = lab.shape
    h, w = max(8, int(round(H * s))), max(8, int(round(W * s)))
    im2, lb2 = _resize_bilinear(img, h, w), _resize_nn(lab, h, w)
    out_im = np.zeros_like(img)
    out_lb = np.full_like(lab, 255)
    if s >= 1:
        y, x = int(oy * (h - H)), int(ox * (w - W))
        out_im[:] = im2[y:y + H, x:x + W]
        out_lb[:] = lb2[y:y + H, x:x + W]
    else:
        y, x = int(oy * (H - h)), int(ox * (W - w))
        out_im[y:y + h, x:x + w] = im2
        out_lb[y:y + h, x:x + w] = lb2
    return out_im, out_lb


# ---------------------------------------------------------------- families
def _u(rng, lo, hi):
    return float(rng.uniform(lo, hi))


def _two_sided(rng, inner, outer):
    """Sample |x| in [inner, outer] with random sign (used for 'shift' ranges)."""
    return float(rng.uniform(inner, outer) * rng.choice([-1, 1]))


def sample_photometric(rng, mode):
    if mode == "train":
        return dict(brightness=_u(rng, -0.12, 0.12), contrast=_u(rng, 0.75, 1.25),
                    saturation=_u(rng, 0.7, 1.3), gamma=_u(rng, 0.8, 1.25),
                    gains=[_u(rng, 0.92, 1.08) for _ in range(3)])
    return dict(brightness=_two_sided(rng, 0.15, 0.25), contrast=float(rng.choice([_u(rng, 0.5, 0.7), _u(rng, 1.3, 1.5)])),
                saturation=float(rng.choice([_u(rng, 0.3, 0.6), _u(rng, 1.4, 1.7)])),
                gamma=float(rng.choice([_u(rng, 0.6, 0.78), _u(rng, 1.3, 1.6)])),
                gains=[_u(rng, 0.82, 1.18) for _ in range(3)])


def sample_blur_noise(rng, mode):
    if mode == "train":
        return dict(sigma=_u(rng, 0.0, 1.5), noise=_u(rng, 0.0, 8.0))
    return dict(sigma=_u(rng, 1.8, 3.0), noise=_u(rng, 10.0, 18.0))


def sample_scale(rng, mode):
    s = _u(rng, 0.75, 1.35) if mode == "train" else float(rng.choice([_u(rng, 0.5, 0.7), _u(rng, 1.45, 1.8)]))
    return dict(s=s, oy=_u(rng, 0, 1), ox=_u(rng, 0, 1))


def sample_combo(rng, mode):
    # moderate combination: each component at roughly half strength
    p = sample_photometric(rng, mode)
    p["brightness"] *= 0.5
    p["contrast"] = 1 + (p["contrast"] - 1) * 0.5
    p["saturation"] = 1 + (p["saturation"] - 1) * 0.5
    b = sample_blur_noise(rng, mode)
    sc = sample_scale(rng, mode)
    sc["s"] = 1 + (sc["s"] - 1) * 0.5
    return dict(photo=p, sigma=b["sigma"] * 0.5, noise=b["noise"] * 0.5, **sc)


def sample_jpeg(rng, mode):
    # quality 1..95 of PIL's encoder (4:2:0 chroma subsampling, PIL default); lower = stronger artefacts
    q = int(rng.integers(15, 41)) if mode == "train" else int(rng.integers(5, 13))
    return dict(quality=q)


def _jpeg(img: Array, quality: int) -> Array:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB")).copy()


def sample_haze(rng, mode):
    a = _u(rng, 0.1, 0.35) if mode == "train" else _u(rng, 0.4, 0.6)
    return dict(alpha=a, airlight=_u(rng, 0.7, 0.95))


def apply(family: str, img: Array, lab: Array, p: Dict, rng) -> Tuple[Array, Array]:
    if family == "identity":
        return img, lab
    if family == "photometric":
        return _photometric(img, p), lab
    if family == "blur_noise":
        x = _blur(img, p["sigma"]).astype(np.float32)
        x = x + rng.normal(0, p["noise"], size=x.shape)
        return _clip(x), lab
    if family == "scale":
        return _scale(img, lab, p["s"], p["oy"], p["ox"])
    if family == "combo":
        x = _photometric(img, p["photo"])
        x = _blur(x, p["sigma"]).astype(np.float32) + rng.normal(0, p["noise"], size=img.shape)
        return _scale(_clip(x), lab, p["s"], p["oy"], p["ox"])
    if family == "haze":
        x = img.astype(np.float32) / 255
        x = x * (1 - p["alpha"]) + p["airlight"] * p["alpha"]
        return _clip(x * 255), lab
    if family == "jpeg":
        return _jpeg(img, p["quality"]), lab
    raise KeyError(family)


SAMPLERS: Dict[str, Callable] = {
    "identity": lambda rng, mode: {},
    "photometric": sample_photometric,
    "blur_noise": sample_blur_noise,
    "scale": sample_scale,
    "combo": sample_combo,
    "haze": sample_haze,
    "jpeg": sample_jpeg,
}
DEV_FAMILIES = ["photometric", "blur_noise", "scale", "combo"]
RESERVE_FAMILIES = ["haze", "jpeg"]
VERIFY_FAMILIES = DEV_FAMILIES + RESERVE_FAMILIES


def transform(family: str, img: Array, lab: Array, rng: np.random.Generator, mode: str = "train"):
    """Sample parameters and apply. Returns (img, lab, params)."""
    p = SAMPLERS[family](rng, mode)
    im2, lb2 = apply(family, img, lab, p, rng)
    assert im2.shape == img.shape and lb2.shape == lab.shape
    return im2, lb2, p


def mixed_family(image_id: str) -> str:
    """Development family applied to this image in the `shift:mixed` evaluation variant
    (fixed by a hash of the image id, so it never depends on results)."""
    import hashlib

    return DEV_FAMILIES[int(hashlib.sha256(image_id.encode()).hexdigest(), 16) % len(DEV_FAMILIES)]


def verification_family(image_id: str) -> str:
    """Family applied to this verification image (Cityscapes val), fixed once by a salted hash of its id:
    the four development families and the two reserve ones (haze, jpeg)."""
    import hashlib

    h = int(hashlib.sha256(f"verification|{image_id}".encode()).hexdigest(), 16)
    return VERIFY_FAMILIES[h % len(VERIFY_FAMILIES)]


def shifted_variant_seed(image_id: str, family: str, base_seed: int) -> int:
    """Deterministic per-image seed for the shifted evaluation variant."""
    import hashlib

    h = hashlib.sha256(f"{image_id}|{family}|{base_seed}".encode()).hexdigest()
    return int(h[:8], 16)
