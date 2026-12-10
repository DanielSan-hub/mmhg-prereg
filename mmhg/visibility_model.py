"""GPU part of the visibility check (controllo «sapere quando non si vede»): the frozen S²-Corr, its official forward
with two taps, and everything measured through it.

  * build_vitl: the released S²-Corr ViT-L CS-7 checkpoint, built as in the per-domain study (official config,
    EVA02-CLIP-L into the CLIP towers, then the checkpoint); build_vitb: our ViT-B base of the preregistration.
  * Runner.forward: the OFFICIAL forward (S2Corr.inference_sliding_window, unchanged); a wrapper on
    clip_model.encode_dense keeps the dense CLIP features of the windows (the input of the correlation), a hook on
    the head keeps its window logits (only for the code check).
  * cues 7 and 8: cosine similarity of each window token with text embeddings (official templates, averaged), the
    max/difference taken per token, then carried to the image by the SAME steps the official code applies to the
    window logits (bilinear resize to the window, average of overlapping windows, crop, resize to the original size);
    the code check verifies those steps by rebuilding the official output from the window logits.
  * reproduction (mIoU on ACDC train, the paper's ACDC-19), calibration of the bins (ACDC train, labels never read),
    measurement of ACDC val (per-image histograms, see mmhg/visibility.py).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from mmhg import visibility as V


def _identity(x):
    return x


def _worker_init(_):
    import torch

    torch.set_num_threads(1)


def sha256_file(path: str) -> str:
    """sha256 of a big file, cached next to it (as the per-domain study)."""
    side = Path(str(path) + ".sha256")
    try:
        if side.exists() and side.stat().st_mtime >= Path(path).stat().st_mtime:
            return side.read_text().strip()
    except OSError:
        pass
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    d = h.hexdigest()
    try:
        side.write_text(d)
    except OSError:
        pass
    return d


# ------------------------------------------------------------------ models
def build_vitl(cfg: Dict):
    """Released S²-Corr ViT-L (CS-7): official config, EVA02-CLIP-L as CACHE_DIR, then the checkpoint. Returns (model, info)."""
    import torch
    from mmhg import s2corr_bridge as B

    m = cfg["model"]["vitl"]
    for p, what in ((m["eva_weights"], "pesi EVA02-CLIP-L"), (m["checkpoint"], "checkpoint ufficiale ViT-L")):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{what} non trovato: {p}")
    torch.set_float32_matmul_precision("high")                 # as the official train_net.main
    opts = ["SEED", "0", "MODEL.SEM_SEG_HEAD.CACHE_DIR", m["eva_weights"],
            "MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON", m["class_json"]] + list(m.get("opts", []))
    model, d2cfg = B.build_model(cfg["paths"]["s2corr_repo"], m["config"], "", opts, device=cfg["model"].get("device", "cuda"))
    torch.backends.cudnn.benchmark = False
    sd = torch.load(m["checkpoint"], map_location="cpu")
    sd = sd.get("model", sd)
    res = model.load_state_dict(sd, strict=False)
    params = {n for n, _ in model.named_parameters()}
    missing = [k for k in res.missing_keys if k in params]
    if missing:
        raise RuntimeError(f"il checkpoint non contiene {len(missing)} parametri del modello, per esempio {missing[:3]}")
    model.eval()
    info = {"name": "vitl", "tag": "vitl:" + sha256_file(m["checkpoint"])[:12],
            "min_size_test": int(d2cfg.INPUT.MIN_SIZE_TEST), "max_size_test": int(d2cfg.INPUT.MAX_SIZE_TEST),
            "unexpected_keys": len(res.unexpected_keys)}
    return model, info


def build_vitb(cfg: Dict, root: Path):
    """Our ViT-B base of the preregistration (configs/prereg.yaml, base section), vocabulary set to the 19 names."""
    import torch
    from mmhg import s2corr_bridge as B
    from mmhg.config import load_yaml

    pc = load_yaml(str(root / cfg["model"]["vitb"]["prereg_config"]))
    b = pc["base"]
    for p, what in ((b["eva_weights"], "pesi EVA02-CLIP-B"), (b["weights"], "base ViT-B")):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{what} non trovata: {p}")
    torch.set_float32_matmul_precision("high")
    opts = ["SEED", "0", "MODEL.SEM_SEG_HEAD.CACHE_DIR", b["eva_weights"],
            "MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON", pc["vocabulary"]["source_json"],
            "MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON", pc["vocabulary"]["full_json"]] + list(b.get("opts", []))
    model, d2cfg = B.build_model(pc["paths"]["s2corr_repo"], b["config"], b["weights"], opts,
                                 device=cfg["model"].get("device", "cuda"))
    torch.backends.cudnn.benchmark = False
    B.set_vocabulary(model, V.CS19_NAMES)
    model.eval()
    info = {"name": "vitb", "tag": "vitb:" + sha256_file(b["weights"])[:12],
            "min_size_test": int(d2cfg.INPUT.MIN_SIZE_TEST), "max_size_test": int(d2cfg.INPUT.MAX_SIZE_TEST)}
    return model, info


# ------------------------------------------------------------------ the runner
class Runner:
    """Official forward with taps; text embeddings; the official window steps applied to other per-window maps."""

    def __init__(self, model, info: Dict, device=None):
        import torch

        self.model = model
        self.info = info
        self.dev = device if device is not None else next(model.parameters()).device
        self.pr = model.sem_seg_head.predictor
        self.clip = self.pr.clip_model
        self._taps: Optional[list] = None
        self._orig_encode = self.clip.encode_dense
        self.clip.encode_dense = self._encode_tap
        self.E19 = self.Eph = self.Ebank = None
        self.torch = torch

    def _encode_tap(self, *a, **k):
        out = self._orig_encode(*a, **k)
        if self._taps is not None:
            self._taps.append(out)
        return out

    # -- the official forward
    def forward(self, x_chw: np.ndarray, H: int, W: int, tap: bool = False, head: bool = False):
        """p [19, H, W] (official output) and, on request, the dense window features [L, N, D] and window logits."""
        torch = self.torch
        inp = {"image": torch.from_numpy(np.ascontiguousarray(x_chw)).to(self.dev), "height": int(H), "width": int(W)}
        logits: List = []
        hk = self.model.sem_seg_head.register_forward_hook(lambda m, i, o: logits.append(o)) if head else None
        self._taps = [] if tap else None
        try:
            with torch.no_grad():
                p = self.model([inp])[0]["sem_seg"]
        finally:
            if hk is not None:
                hk.remove()
            taps, self._taps = self._taps, None
        if tap and len(taps) != 1:
            raise RuntimeError(f"encode_dense chiamato {len(taps)} volte in un passaggio (atteso 1)")
        if head and len(logits) != 1:
            raise RuntimeError(f"la testa è stata chiamata {len(logits)} volte in un passaggio (attesa 1)")
        return p, (taps[0] if tap else None), (logits[0] if head else None)

    # -- text
    def raw_text(self, names: Sequence, key: str = "__visibilita__"):
        """[N, P, D] from the official get_text_embeds with the official templates (cache entry removed after)."""
        torch = self.torch
        pr = self.pr
        was = pr.training
        pr.eval()
        pr.cache.pop(key, None)
        try:
            with torch.no_grad():
                e = pr.get_text_embeds(list(names), pr.prompt_templates, pr.clip_model, None, cache_key=key)
            return e.detach().float().clone()
        finally:
            pr.cache.pop(key, None)
            pr.train(was)

    def text(self, names: Sequence[str], chunk: int = 128):
        """[N, D]: template-averaged, normalized embeddings of names (normalized like the class names)."""
        torch = self.torch
        out = []
        for i in range(0, len(names), chunk):
            e = self.raw_text(self.pr.normalize_class_texts(list(names[i:i + chunk])))
            out.append(torch.nn.functional.normalize(e.mean(1), dim=-1))
        return torch.cat(out)

    def prepare_text(self, phrases: Sequence[str], bank: Sequence[str], cache: Optional[Path] = None) -> Dict:
        torch = self.torch
        self.E19 = torch.nn.functional.normalize(self.raw_text(self.pr.test_class_texts).mean(1), dim=-1)
        self.Eph = self.text(phrases)
        key = V.sha12([self.info.get("tag"), list(bank), list(self.pr.prompt_templates)])
        if cache is not None and (cache / f"banca_{key}.pt").exists():
            self.Ebank = torch.load(cache / f"banca_{key}.pt", map_location=self.dev)
        else:
            self.Ebank = self.text(bank)
            if cache is not None:
                cache.mkdir(parents=True, exist_ok=True)
                torch.save(self.Ebank, cache / f"banca_{key}.pt")
        return {"n_classi": int(self.E19.shape[0]), "n_frasi": int(self.Eph.shape[0]), "n_banca": int(self.Ebank.shape[0]),
                "dim": int(self.E19.shape[1])}

    # -- the official window steps
    def windows(self):
        from mmhg.s2corr_bridge import _window_starts

        m = self.model
        K = int(m.sw_kernel)
        stride = int(K * (1.0 - float(m.sw_overlap)))
        Hs, Ws = (int(v) for v in m.sw_out_res)
        coords = [(y, x) for y in _window_starts(Hs, K, stride) for x in _window_starts(Ws, K, stride)]
        return coords, K, (Hs, Ws)

    def tail(self, maps, H: int, W: int, after=None):
        """Per-window maps [L, T, s, s] -> [T, H, W] by the official steps: bilinear resize to the window (then
        `after`, e.g. the sigmoid of the official code), average of the overlapping windows, crop, resize."""
        torch = self.torch
        F = torch.nn.functional
        coords, K, (Hs, Ws) = self.windows()
        if maps.dim() != 4 or maps.shape[0] != len(coords):
            raise RuntimeError(f"mappe per finestra di forma {tuple(maps.shape)}: le finestre ufficiali sono {len(coords)}")
        z = F.interpolate(maps, size=K, mode="bilinear", align_corners=False)
        if after is not None:
            z = after(z)
        canvas = torch.zeros(1, z.size(1), Hs, Ws, device=z.device, dtype=z.dtype)
        weight = torch.zeros(1, 1, Hs, Ws, device=z.device, dtype=z.dtype)
        for i, (y, x) in enumerate(coords):
            canvas[:, :, y:y + K, x:x + K] += z[i:i + 1]
            weight[:, :, y:y + K, x:x + K] += 1
        out = (canvas / weight.clamp_min(1e-6))[:, :, :Hs, :Ws]
        return F.interpolate(out, size=(int(H), int(W)), mode="bilinear", align_corners=False)[0]

    def token_grid(self, dense):
        """[L, N, D] window features -> [L, s, s, D] (a leading class token, if any, dropped)."""
        if dense.dim() != 3:
            raise RuntimeError(f"caratteristiche dense di forma {tuple(dense.shape)} (attese [finestre, token, canali])")
        L, N, D = dense.shape
        s = math.isqrt(N)
        if s * s == N:
            t = dense
        elif math.isqrt(N - 1) ** 2 == N - 1:
            s = math.isqrt(N - 1)
            t = dense[:, 1:]
        else:
            raise RuntimeError(f"{N} token per finestra: non è una griglia quadrata")
        return t.reshape(L, s, s, D).float()

    def text_cues(self, dense, H: int, W: int, chunk: int = 1024):
        """Cues 7 and 8 at the original resolution: [2, H, W]."""
        torch = self.torch
        t = self.token_grid(dense)
        L, s, _, D = t.shape
        f = torch.nn.functional.normalize(t.reshape(-1, D), dim=-1)
        cls = f @ self.E19.t().to(f)
        ph = f @ self.Eph.t().to(f)
        best = torch.full((f.shape[0],), -float("inf"), device=f.device)
        for i in range(0, self.Ebank.shape[0], chunk):
            best = torch.maximum(best, (f @ self.Ebank[i:i + chunk].t().to(f)).max(1).values)
        s7 = ph.max(1).values - cls.max(1).values
        s8 = -best
        maps = torch.stack([s7, s8], 1).reshape(L, s, s, 2).permute(0, 3, 1, 2).contiguous()
        return self.tail(maps, H, W)

    # -- one image, every cue
    def cues(self, sample: Dict, cue_cfg: Dict):
        """The eight cue maps [8, H, W] (float32, on the device) and the base prediction [H, W]."""
        torch = self.torch
        H, W = int(sample["H"]), int(sample["W"])
        p, dense, _ = self.forward(sample["x"], H, W, tap=True)
        if tuple(p.shape[-2:]) != (H, W):
            raise RuntimeError(f"uscita {tuple(p.shape)} per un'immagine {H}x{W}")
        pred = p.argmax(0)
        out = torch.empty((V.K_CUES, H, W), dtype=torch.float32, device=p.device)
        out[0:2] = V.model_cues(p)
        del p
        img = torch.from_numpy(sample["img"]).to(out.device)
        out[2:5] = V.physical_cues(img, int(cue_cfg["finestra_luce"]), int(cue_cfg["finestra_nebbia"]))
        dis = torch.zeros((H, W), dtype=torch.float32, device=out.device)
        for xe in sample["edits"]:
            pe = self.forward(xe, H, W)[0]
            dis += (pe.argmax(0) != pred).float()
            del pe
        out[5] = dis / float(len(sample["edits"]))
        out[6:8] = self.text_cues(dense, H, W)
        return out, pred


# ------------------------------------------------------------------ data loading
class Images:
    """torch Dataset over manifest items: original image, model input, edited inputs, label, invalid mask."""

    def __init__(self, items: List[Dict], short: int, max_size: int, with_edits: bool, with_label: bool,
                 with_inv: bool, edit_cfg: Optional[Dict] = None):
        self.items, self.short, self.max_size = items, short, max_size
        self.with_edits, self.with_label, self.with_inv, self.edit_cfg = with_edits, with_label, with_inv, edit_cfg

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        try:
            img = V.read_image(it["image"])
            H, W = img.shape[:2]
            out = {"index": i, "id": it["id"], "H": H, "W": W}
            out["x"] = np.ascontiguousarray(V.resize_shortest_edge(img, self.short, self.max_size).transpose(2, 0, 1))
            if self.with_edits:
                out["img"] = img
                out["edits"] = [np.ascontiguousarray(V.resize_shortest_edge(e, self.short, self.max_size).transpose(2, 0, 1))
                                for e in V.edits(img, self.edit_cfg)]
            if self.with_label:
                lab = V.read_gray(it["label"])
                if lab.shape != (H, W):
                    return {"index": i, "id": it["id"], "error": f"immagine {W}x{H} ed etichetta {lab.shape[1]}x{lab.shape[0]}"}
                out["label"] = lab
            if self.with_inv:
                inv = V.read_gray(it["inv"]) > 0
                if inv.shape != (H, W):
                    return {"index": i, "id": it["id"], "error": f"immagine {W}x{H} e maschera {inv.shape[1]}x{inv.shape[0]}"}
                out["inv"] = inv
            return out
        except Exception as e:  # noqa: BLE001
            return {"index": i, "id": it["id"], "error": f"{type(e).__name__}: {e}"}


def loader(ds, workers: int):
    from torch.utils.data import DataLoader

    kw = {"worker_init_fn": _worker_init, "prefetch_factor": 2} if workers else {}
    return DataLoader(ds, batch_size=None, shuffle=False, num_workers=workers, collate_fn=_identity, **kw)


# ------------------------------------------------------------------ code check
def code_check(runner: Runner, samples: Sequence[Dict], cue_cfg: Dict, n_bins: int, tol: float = 1e-4,
               emb_tol: float = 1e-5) -> Dict:
    """On real ACDC train images, before anything is kept: (1) the official output rebuilt from the window logits by
    our window steps (the ones cues 7 and 8 use) matches the official output; (2) two identical forward passes agree;
    (3) the dense features form a square grid, one per official window; (4) our class-name embeddings equal the
    ones the official forward cached; (5) the whole per-image measurement runs (cues finite, histograms add up)."""
    torch = runner.torch
    rows = []
    for s in samples:
        H, W = int(s["H"]), int(s["W"])
        p, dense, logits = runner.forward(s["x"], H, W, tap=True, head=True)
        rep = runner.tail(logits, H, W, after=torch.sigmoid)
        p2 = runner.forward(s["x"], H, W)[0]
        cached = runner.pr.cache.get("default") if isinstance(runner.pr.cache, dict) else None
        mine = runner.raw_text(runner.pr.test_class_texts)
        # our class embeddings vs the ones the official forward cached: a different value is an error; a missing
        # entry or another layout only means the comparison cannot be made (reported, not blocking)
        if cached is not None and tuple(cached.shape) == tuple(mine.shape):
            emb = float((mine - cached.float().to(mine.device)).abs().max())
        else:
            emb = float("nan")
        grid = runner.token_grid(dense)
        coords, _, _ = runner.windows()
        rows.append({"id": s["id"], "tail": float((rep.float() - p.float()).abs().max()),
                     "repeat": float((p2.float() - p.float()).abs().max()), "emb": emb,
                     "grid": list(grid.shape[:3]), "windows": len(coords), "logits": list(logits.shape),
                     "grid_ok": int(grid.shape[0]) == len(coords)})
        del p, p2, dense, logits, rep
    s = samples[0]
    cues, pred = runner.cues(s, cue_cfg)
    finite = bool(torch.isfinite(cues).all())
    edges = V.quantile_edges([cues[k].flatten().cpu().numpy()[::7] for k in range(V.K_CUES)], n_bins)
    lab = torch.from_numpy(s["label"]).to(cues.device) if "label" in s else torch.zeros_like(pred, dtype=torch.uint8)
    inv = torch.zeros_like(pred, dtype=torch.bool)
    inv[: inv.shape[0] // 3] = True
    H1, H2 = V.image_histograms(cues, edges, lab, pred, inv, n_bins)
    n_lab = int((lab != V.IGNORE).sum())
    hist_ok = all(int(H1[k].sum()) == n_lab for k in range(V.K_CUES))
    worst = {k: max(r[k] for r in rows) for k in ("tail", "repeat")}
    embs = [r["emb"] for r in rows if r["emb"] == r["emb"]]
    worst["emb"] = max(embs) if embs else float("nan")
    emb_ok = (not embs) or worst["emb"] <= emb_tol
    ok = (worst["tail"] <= tol and worst["repeat"] <= tol and emb_ok and all(r["grid_ok"] for r in rows)
          and finite and hist_ok)
    ranges = {V.CUES[k][0]: [float(cues[k].min()), float(cues[k].max())] for k in range(V.K_CUES)}
    return {"ok": bool(ok), "worst": worst, "rows": rows, "cues_finite": finite, "hist_ok": hist_ok, "cue_ranges": ranges,
            "tol": tol, "emb_tol": emb_tol}


# ------------------------------------------------------------------ reproduction (mIoU on ACDC train)
def miou_d2(conf: np.ndarray) -> float:
    """detectron2 SemSegEvaluator: mean IoU over the classes with ground-truth pixels. conf[gt, pred]."""
    conf = conf.astype(np.float64)
    tp = np.diag(conf)
    gt = conf.sum(1)
    pr = conf.sum(0)
    union = gt + pr - tp
    use = (gt > 0) & (union > 0)
    return 100.0 * float((tp[use] / union[use]).sum() / max(use.sum(), 1))


def reproduce(runner: Runner, items: List[Dict], out: Path, workers: int, log=print, chunk: int = 100) -> Dict:
    """Confusion matrices of the official output on ACDC train, in resumable blocks; mIoU-19."""
    torch = runner.torch
    tag = runner.info["tag"]
    d = out / "riproduzione"
    d.mkdir(parents=True, exist_ok=True)
    short, mx = runner.info["min_size_test"], runner.info["max_size_test"]
    confs = {}
    t0 = time.time()
    for b0 in range(0, len(items), chunk):
        part = items[b0:b0 + chunk]
        f = d / f"blocco_{b0 // chunk:03d}.npz"
        if f.exists():
            z = np.load(f, allow_pickle=False)
            if str(z["tag"]) == tag and [str(x) for x in z["ids"]] == [it["id"] for it in part]:
                for i, c in zip(z["ids"], z["conf"]):
                    confs[str(i)] = c
                continue
        cc = np.zeros((len(part), V.C19, V.C19), np.int64)
        for s in loader(Images(part, short, mx, False, True, False), workers):
            if "error" in s:
                raise RuntimeError(f"{s['id']}: {s['error']}")
            p = runner.forward(s["x"], s["H"], s["W"])[0]
            gt = torch.from_numpy(s["label"].astype(np.int64)).to(p.device)
            v = gt != V.IGNORE
            idx = gt[v] * V.C19 + p.argmax(0)[v]
            cc[s["index"]] = torch.bincount(idx, minlength=V.C19 * V.C19).view(V.C19, V.C19).cpu().numpy()
            del p
        np.savez_compressed(f, ids=np.array([it["id"] for it in part]), conf=cc, tag=np.array(tag))
        for it, c in zip(part, cc):
            confs[it["id"]] = c
        done = min(b0 + chunk, len(items))
        el = time.time() - t0
        log(f"  riproduzione: {done}/{len(items)} immagini ({el / 60:.1f} min)")
    total = sum(confs[it["id"]] for it in items)
    return {"miou": miou_d2(total), "n": len(items), "per_class_iou": per_class_iou(total)}


def per_class_iou(conf: np.ndarray) -> List[float]:
    conf = conf.astype(np.float64)
    tp = np.diag(conf)
    union = conf.sum(1) + conf.sum(0) - tp
    return [float(100 * t / u) if u > 0 else float("nan") for t, u in zip(tp, union)]


# ------------------------------------------------------------------ calibration of the bins (labels never read)
def calibrate(runner: Runner, items: List[Dict], cue_cfg: Dict, n_bins: int, per_image: int, workers: int,
              log=print) -> Dict:
    torch = runner.torch
    short, mx = runner.info["min_size_test"], runner.info["max_size_test"]
    samples = [[] for _ in range(V.K_CUES)]
    for s in loader(Images(items, short, mx, True, False, False, cue_cfg), workers):
        if "error" in s:
            raise RuntimeError(f"{s['id']}: {s['error']}")
        cues, _ = runner.cues(s, cue_cfg)
        n = cues.shape[1] * cues.shape[2]
        rng = np.random.default_rng(int(hashlib.sha256(s["id"].encode()).hexdigest()[:8], 16))
        idx = torch.from_numpy(rng.choice(n, size=min(per_image, n), replace=False)).to(cues.device)
        flat = cues.reshape(V.K_CUES, -1)[:, idx].cpu().numpy()
        for k in range(V.K_CUES):
            samples[k].append(flat[k])
        del cues
    edges = V.quantile_edges([np.concatenate(s) for s in samples], n_bins)
    log(f"  calibrazione: {len(items)} immagini di ACDC train, bin per indizio " + ", ".join(str(len(e) + 1) for e in edges))
    return {"edges": edges, "hash": V.sha12(edges), "n_images": len(items), "per_image": per_image}


# ------------------------------------------------------------------ measurement of ACDC val
def safe_name(iid: str) -> str:
    return iid.replace("/", "__")


def measure_val(runner: Runner, items: List[Dict], out: Path, edges: List[List[float]], cue_cfg: Dict, n_bins: int,
                meta: Dict, workers: int, log=print) -> Dict:
    """Per-image histograms of the eight cues (resumable: an image whose file has the same meta is not redone)."""
    torch = runner.torch
    d = out / "misure"
    d.mkdir(parents=True, exist_ok=True)
    mstr = json.dumps(meta, sort_keys=True)
    todo = []
    for it in items:
        f = d / (safe_name(it["id"]) + ".npz")
        if f.exists():
            try:
                with np.load(f, allow_pickle=False) as z:
                    if str(z["meta"]) == mstr:
                        continue
            except Exception:  # noqa: BLE001
                pass
        todo.append(it)
    if not todo:
        return {"done": 0}
    short, mx = runner.info["min_size_test"], runner.info["max_size_test"]
    t0 = time.time()
    n = 0
    for s in loader(Images(todo, short, mx, True, True, True, cue_cfg), workers):
        if "error" in s:
            raise RuntimeError(f"{s['id']}: {s['error']}")
        cues, pred = runner.cues(s, cue_cfg)
        lab = torch.from_numpy(s["label"]).to(cues.device)
        inv = torch.from_numpy(s["inv"]).to(cues.device)
        H1, H2 = V.image_histograms(cues, edges, lab, pred, inv, n_bins)
        np.savez_compressed(d / (safe_name(s["id"]) + ".npz"), H1=H1, H2=H2, meta=np.array(mstr))
        del cues, pred
        n += 1
        if n % 25 == 0 or n == len(todo):
            el = time.time() - t0
            log(f"  misura ACDC val: {n}/{len(todo)} immagini ({el / 60:.1f} min, {el / n:.1f} s per immagine)")
    return {"done": n}


def load_val(out: Path, items: List[Dict], meta: Dict):
    """Per-image (H1, H2) in manifest order, read one at a time (a generator); raises if an image is missing or was
    measured with other settings."""
    mstr = json.dumps(meta, sort_keys=True)
    for it in items:
        f = out / "misure" / (safe_name(it["id"]) + ".npz")
        if not f.exists():
            raise FileNotFoundError(f"manca la misura di {it['id']}: rilancia ./visibilita.sh misura")
        with np.load(f, allow_pickle=False) as z:
            if str(z["meta"]) != mstr:
                raise RuntimeError(f"{it['id']} misurata con impostazioni diverse da quelle registrate")
            yield z["H1"].astype(np.float64), z["H2"].astype(np.float64)
