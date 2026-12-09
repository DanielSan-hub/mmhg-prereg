"""A small stand-in with the SAME attribute layout and call semantics as S2Corr
that MMHG relies on, used to test scripts/run.py end-to-end without Detectron2
or the official weights. It reproduces on purpose:
  * EVA-style attention reading q_proj/v_proj weights through F.linear;
  * forward hooks filling `model.layers` from two visual blocks;
  * predictor.get_text_embeds with the vocabulary-blind eval cache;
  * train -> {'loss_sem_seg'} (sigmoid BCE on one-hot, 7 classes),
    eval -> [{'sem_seg': [C, height, width]}].
It is NOT S²-Corr: numbers produced with it mean nothing.
"""
from __future__ import annotations

import hashlib

import torch
import torch.nn.functional as F
from torch import nn


class Attn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.proj = nn.Linear(d, d)

    def forward(self, x):
        q = F.linear(input=x, weight=self.q_proj.weight)
        k = F.linear(input=x, weight=self.k_proj.weight)
        v = F.linear(input=x, weight=self.v_proj.weight)
        a = torch.softmax(q @ k.transpose(1, 2) / q.shape[-1] ** 0.5, -1)
        return self.proj(a @ v)


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attn(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class Visual(nn.Module):
    def __init__(self, d=48, depth=4, patch=32):
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv2d(3, d, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d) for _ in range(depth)])


class Text(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.table = nn.Embedding(4096, d)
        self.in_proj_weight = nn.Parameter(torch.eye(d))

    def encode(self, names, templates):
        idx = torch.tensor([int(hashlib.sha256(f"{t}|{n}".encode()).hexdigest(), 16) % 4096
                            for n in names for t in templates], device=self.table.weight.device)
        e = self.table(idx) @ self.in_proj_weight
        return e.view(len(names), len(templates), -1)


class ClipModel(nn.Module):
    def __init__(self, d=48):
        super().__init__()
        self.visual = Visual(d)
        self.text = Text(d)

    def encode_dense(self, image, normalize=False, keep_shape=False, mode="csa"):
        v = self.visual
        t = v.embed(image).flatten(2).transpose(1, 2)
        t = torch.cat([v.cls.expand(t.shape[0], -1, -1), t], 1)
        for b in v.blocks:
            t = b(t)
        t = t[:, 1:]
        return F.normalize(t, dim=-1) if normalize else t


class Predictor(nn.Module):
    def __init__(self, train_names, test_names):
        super().__init__()
        self.clip_model = ClipModel()
        self.class_texts = self.normalize_class_texts(train_names)
        self.test_class_texts = self.normalize_class_texts(test_names)
        self.prompt_templates = ["a photo of {}", "{} in a city"]
        self.head = nn.Conv2d(1, 1, 3, padding=1)
        self.cache = {}
        self.logit_scale = 10.0          # tests raise it to get confident (saturated) scores

    @staticmethod
    def normalize_class_texts(class_texts):
        return [str(c) for c in class_texts]

    def get_text_embeds(self, classnames, templates, clip_model, prompt=None, cache_key="default"):
        if not self.training and cache_key in self.cache:          # vocabulary-blind, like the official code
            return self.cache[cache_key]
        e = F.normalize(clip_model.text.encode(list(classnames), templates), dim=-1)
        if not self.training:
            self.cache[cache_key] = e
        return e

    def forward(self, dense, hw):
        text = self.class_texts if self.training else self.test_class_texts
        t = self.get_text_embeds(text, self.prompt_templates, self.clip_model).mean(1)
        t = F.normalize(t, dim=-1)
        c = torch.einsum("bnd,td->btn", dense, t) * self.logit_scale     # [B, T, N]
        B_, T, _ = c.shape
        c = c.reshape(B_ * T, 1, *hw)
        return (c + self.head(c)).reshape(B_, T, *hw)


class SemSegHead(nn.Module):
    def __init__(self, train_names, test_names):
        super().__init__()
        self.predictor = Predictor(train_names, test_names)
        self.ignore_value = 255

    def forward(self, dense, hw):
        """Window logits [L, C, h, w], like the official head called by inference_sliding_window."""
        return self.predictor(dense, hw)


class FakeS2Corr(nn.Module):
    def __init__(self, train_names, test_names):
        super().__init__()
        self.sem_seg_head = SemSegHead(train_names, test_names)
        self.register_buffer("clip_pixel_mean", torch.tensor([122.8, 116.7, 104.1]).view(-1, 1, 1), False)
        self.register_buffer("clip_pixel_std", torch.tensor([68.5, 66.6, 70.3]).view(-1, 1, 1), False)
        self.clip_resolution = (256, 256)
        self.layers = []
        for l in (1, 2):
            self.sem_seg_head.predictor.clip_model.visual.blocks[l].register_forward_hook(
                lambda m, _, o: self.layers.append(o))

    @property
    def device(self):
        return self.clip_pixel_mean.device

    def _logits(self, x):
        clip = self.sem_seg_head.predictor.clip_model
        xc = (x - self.clip_pixel_mean) / self.clip_pixel_std
        xc = F.interpolate(xc, size=self.clip_resolution, mode="bilinear", align_corners=False)
        self.layers = []
        dense = clip.encode_dense(xc, normalize=True, keep_shape=False, mode="csa")
        s = self.clip_resolution[0] // clip.visual.patch
        return self.sem_seg_head.predictor(dense, (s, s))

    def forward(self, batched_inputs):
        x = torch.stack([b["image"].to(self.device) for b in batched_inputs])
        out = self._logits(x)
        if self.training:
            y = torch.stack([b["sem_seg"].to(self.device) for b in batched_inputs])
            out = F.interpolate(out, size=y.shape[-2:], mode="bilinear", align_corners=False)
            mask = y != 255
            o = out.permute(0, 2, 3, 1)
            tgt = torch.zeros_like(o)
            tgt[mask] = F.one_hot(y[mask], num_classes=o.shape[-1]).float()
            return {"loss_sem_seg": F.binary_cross_entropy_with_logits(o, tgt)}
        h = batched_inputs[0].get("height", x.shape[-2]); w = batched_inputs[0].get("width", x.shape[-1])
        return [{"sem_seg": F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)[0].sigmoid()}]


class FakeSW(FakeS2Corr):
    """FakeS2Corr whose eval path is an @torch.no_grad() inference_sliding_window with the SAME steps as the
    official S2Corr.inference_sliding_window: the image resized to sw_out_res, windows of sw_kernel with
    sw_overlap, CLIP features per window, the head called ONCE on all windows inside autocast, bilinear resize
    of the logits to the window, sigmoid, average of the overlapping windows on a canvas, resize to the original
    size. readout_logits relies on these steps (window logits from a hook on sem_seg_head)."""
    sliding_window = True
    sw_kernel = 64
    sw_overlap = 0.333
    sw_out_res = (64, 128)

    def forward(self, batched_inputs):
        if not self.training and self.sliding_window:
            return self.inference_sliding_window(batched_inputs)
        return super().forward(batched_inputs)

    @torch.no_grad()
    def inference_sliding_window(self, batched_inputs):
        def _make_starts(L: int, K: int, S: int):
            if L <= K:
                return [0]
            starts = list(range(0, L - K + 1, S))
            if starts[-1] != L - K:
                starts.append(L - K)
            return sorted(set(starts))

        K = int(self.sw_kernel)
        stride = int(K * (1.0 - float(self.sw_overlap)))
        out_res = list(self.sw_out_res)
        dtype = self.clip_pixel_mean.dtype                     # float32 like the official code (float64 in tests)
        img = batched_inputs[0]["image"].to(self.device, dtype=dtype)
        img_resized = F.interpolate(img.unsqueeze(0), size=out_res, mode="bilinear", align_corners=False).squeeze(0)
        H, W = int(img_resized.shape[-2]), int(img_resized.shape[-1])
        patches, coords = [], []
        for y in _make_starts(H, K, stride):
            for x in _make_starts(W, K, stride):
                pc = (img_resized[:, y:y + K, x:x + K] - self.clip_pixel_mean) / self.clip_pixel_std
                patches.append(F.interpolate(pc.unsqueeze(0), size=self.clip_resolution, mode="bilinear",
                                             align_corners=False).squeeze(0))
                coords.append((y, x))
        clip = self.sem_seg_head.predictor.clip_model
        self.layers = []
        dense = clip.encode_dense(torch.stack(patches), normalize=True, keep_shape=False, mode="csa")
        s = self.clip_resolution[0] // clip.visual.patch
        with torch.cuda.amp.autocast():
            logits = self.sem_seg_head(dense, (s, s))                                  # [L, C, s, s]
        probs = F.interpolate(logits, size=K, mode="bilinear", align_corners=False).sigmoid()
        canvas = torch.zeros(1, probs.size(1), H, W, device=self.device, dtype=probs.dtype)
        weight = torch.zeros(1, 1, H, W, device=self.device, dtype=probs.dtype)
        for i, (y, x) in enumerate(coords):
            canvas[:, :, y:y + K, x:x + K] += probs[i:i + 1]
            weight[:, :, y:y + K, x:x + K] += 1
        outputs = canvas / weight.clamp_min(1e-6)
        height = batched_inputs[0].get("height", out_res[0])
        width = batched_inputs[0].get("width", out_res[1])
        res = outputs[0][:, :out_res[0], :out_res[1]].expand(1, -1, -1, -1)          # sem_seg_postprocess
        return [{"sem_seg": F.interpolate(res, size=(height, width), mode="bilinear", align_corners=False)[0]}]
