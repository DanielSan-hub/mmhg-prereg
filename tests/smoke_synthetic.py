#!/usr/bin/env python
"""End-to-end smoke test on SYNTHETIC data with a TOY model (CPU).

Purpose: exercise the code paths (manifest, guard, LoRA parametrization on a
module that reads weights through F.linear like EVA-CLIP, training, probes,
utility table, E1 report). Nothing produced here is a scientific result; every
output is stamped SYNTHETIC.

  python tests/smoke_synthetic.py [--out /tmp/mmhg_smoke]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mmhg import manifest as M  # noqa: E402
from mmhg import probes as P  # noqa: E402
from mmhg import s2corr_bridge as B  # noqa: E402
from mmhg import e1  # noqa: E402
from mmhg.adapters import AdapterBank  # noqa: E402
from mmhg.guard import SourceOnlyGuard, TargetAccessError  # noqa: E402
from mmhg.utility import UtilityTable, collect  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run import _variant_image  # noqa: E402

PALETTE = np.array([[128, 64, 128], [232, 35, 244], [70, 70, 70], [107, 142, 35],
                    [180, 130, 70], [60, 20, 220], [142, 0, 0]], np.float32)
# Cityscapes classes that CS-7 never supervises (trainId -> colour): ignored (255) in the CS-7 labels,
# present in the 19-class labels used only by the open-vocabulary diagnostic.
NOVEL = {5: [153, 153, 153], 7: [0, 220, 220], 9: [152, 251, 152]}      # pole, traffic sign, terrain


# --------------------------------------------------------------------- synthetic data
def make_dataset(root: Path, n_cities=8, per_city=12, H=64, W=128, seed=0):
    rng = np.random.default_rng(seed)
    for ci in range(n_cities):
        city = f"synthcity{ci}"
        tint = rng.uniform(0.75, 1.25, 3)                  # city-level appearance shift
        for k in range(per_city):
            lab = np.zeros((H, W), np.uint8)
            lab[: H // 3] = 4                               # sky
            lab[H // 3: H // 2] = rng.choice([2, 3])        # building / vegetation
            lab[H // 2:] = 0                                # road
            lab[H // 2:, : W // 6] = 1                      # sidewalk
            for _ in range(rng.integers(1, 4)):             # cars / persons
                y, x = rng.integers(H // 2, H - 10), rng.integers(0, W - 16)
                lab[y:y + 8, x:x + int(rng.integers(6, 16))] = rng.choice([5, 6])
            ids19 = np.array(M.CS7_TRAIN_IDS, np.uint8)[lab]
            colour = PALETTE[lab]
            x0 = 20 + (7 * k + 3 * ci) % (W - 40)                # positions fixed by (city, index): no extra RNG draws
            x1 = (x0 + 30) % (W - 8)
            for tid, sl in ((5, np.s_[H // 3: H // 2 + 6, x0:x0 + 3]), (9, np.s_[H - 8:, W - 24: W - 4]),
                            (7, np.s_[H // 3 + 2: H // 3 + 8, x1:x1 + 6])):
                ids19[sl] = tid
                colour[sl] = NOVEL[tid]
            img = colour * tint + rng.normal(0, 12, (H, W, 3))
            stem = f"{city}_{k:06d}_000019"
            d_img = root / "leftImg8bit/train" / city; d_img.mkdir(parents=True, exist_ok=True)
            d_gt = root / "gtFine/train" / city; d_gt.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(d_img / f"{stem}_leftImg8bit.png")
            Image.fromarray(ids19).save(d_gt / f"{stem}_gtFine_labelTrainIds.png")


# --------------------------------------------------------------------- toy model
class ToyAttn(nn.Module):
    """Reads weights via F.linear(weight=self.q_proj.weight), like EVA-CLIP."""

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


class ToyBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = ToyAttn(d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class ToyVisual(nn.Module):
    def __init__(self, d=32, depth=2, patch=8):
        super().__init__()
        self.patch = patch
        self.embed = nn.Conv2d(3, d, patch, patch)
        self.blocks = nn.ModuleList([ToyBlock(d) for _ in range(depth)])

    def tokens(self, x):
        t = self.embed(x).flatten(2).transpose(1, 2)
        outs = []
        for b in self.blocks:
            t = b(t); outs.append(t)
        return outs


class ToySeg(nn.Module):
    """Same call interface as S2Corr: train -> {'loss_sem_seg'}, eval -> [{'sem_seg'}]."""

    def __init__(self, n_cls=7, d=32):
        super().__init__()
        self.visual = ToyVisual(d)
        self.text = nn.Parameter(torch.randn(n_cls, d) * 0.5)   # stands in for text embeddings
        self.register_buffer("mean", torch.tensor([123.7, 116.3, 103.5]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([58.4, 57.1, 57.4]).view(1, 3, 1, 1))

    def logits(self, x):
        B_, _, H, W = x.shape
        t = self.visual.tokens((x - self.mean) / self.std)[-1]
        t = F.normalize(t, dim=-1)
        c = torch.einsum("bnd,td->btn", t, F.normalize(self.text, dim=-1)) * 10
        h, w = H // self.visual.patch, W // self.visual.patch
        return F.interpolate(c.view(B_, -1, h, w), size=(H, W), mode="bilinear", align_corners=False)

    def forward(self, batched):
        x = torch.stack([b["image"] for b in batched])
        out = self.logits(x)
        if self.training:
            y = torch.stack([b["sem_seg"] for b in batched])
            return {"loss_sem_seg": F.cross_entropy(out, y, ignore_index=255)}
        # like detectron2 models: output at the original (height, width)
        h, w = batched[0].get("height", out.shape[-2]), batched[0].get("width", out.shape[-1])
        out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return [{"sem_seg": out[0]}]


def toy_extractor(model: ToySeg):
    @torch.no_grad()
    def extract(x):
        hs = model.visual.tokens((x - model.mean) / model.std)
        t = F.normalize(hs[-1], dim=-1)
        c = torch.einsum("bnd,td->btn", t, F.normalize(model.text, dim=-1).detach())
        return {"h": hs, "c": c}
    return extract


# --------------------------------------------------------------------- test
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/mmhg_smoke")
    ap.add_argument("--steps", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        shutil.rmtree(out)
    cs, lab_root, tgt = out / "SYNTHETIC_cityscapes", out / "SYNTHETIC_cs7_labels", out / "SYNTHETIC_target"
    make_dataset(cs)
    tgt.mkdir(parents=True); (tgt / "secret.png").write_bytes(b"x")
    torch.manual_seed(0)
    checks = {}

    # (b) manifest
    with SourceOnlyGuard([str(tgt)]):
        items = M.scan_cityscapes_train(str(cs))
        m = M.build_manifest(items, seed=0, n_probes=16, hash_files=True, source_root=str(cs))
    M.write_frozen(m, str(out / "manifest.json"))
    try:
        M.write_frozen(m, str(out / "manifest.json")); checks["manifest_refuses_overwrite"] = False
    except FileExistsError:
        checks["manifest_refuses_overwrite"] = True
    bad = json.loads((out / "manifest.json").read_text()); bad["splits"]["R"].append(bad["splits"]["T"][0])
    try:
        M.check_manifest(bad); checks["manifest_detects_overlap"] = False
    except AssertionError:
        checks["manifest_detects_overlap"] = True
    checks["manifest_counts"] = m["counts"]

    # guard
    try:
        with SourceOnlyGuard([str(tgt)]):
            Image.open(tgt / "secret.png")
        checks["guard_blocks_target"] = False
    except TargetAccessError:
        checks["guard_blocks_target"] = True

    B.prepare_cs7_labels(m, str(cs), str(lab_root))
    lab0 = np.array(Image.open(lab_root / f"{m['splits']['T'][0]}_cs7.png"))
    checks["labels_remapped_0_6"] = bool(set(np.unique(lab0)) <= set(range(7)) | {255})

    # base trained on T only (toy)
    model = ToySeg()
    # train the base with plain AdamW on all params, same loop helper (no LoRA active)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(0)
    model.train()
    for step in range(150):
        batch = []
        for iid in rng.choice(m["splits"]["T"], 8):
            img, lab = B.load_pair(str(cs), str(lab_root), iid)
            batch.append({"image": torch.from_numpy(img).permute(2, 0, 1).float(), "sem_seg": torch.from_numpy(lab.astype(np.int64))})
        loss = model(batch)["loss_sem_seg"]; opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    checks["toy_base_final_loss"] = float(loss)

    lib = [("photo_s0", "photometric", 0), ("blur_s0", "blur_noise", 0), ("scale_s0", "scale", 0), ("combo_s0", "combo", 0)]
    baselines = [("joint_s0", "mix", 0)]
    img_v, lab_v = B.load_pair(str(cs), str(lab_root), m["splits"]["V"][0])
    with torch.no_grad():
        ref = model.logits(torch.from_numpy(img_v).permute(2, 0, 1).float()[None])
    replicas = [("photo_s1", "photometric", 1)]
    bank = AdapterBank(model, [c for c, _, _ in lib + baselines + replicas], rank=4, alpha=4)
    names = bank.install()
    checks["lora_targets"] = names
    with torch.no_grad():
        noop = model.logits(torch.from_numpy(img_v).permute(2, 0, 1).float()[None])
    checks["noop_bitwise_equal_base"] = bool(torch.equal(ref, noop))

    # (d) train candidates with identical budget and image order
    with SourceOnlyGuard([str(tgt)]):
        for cid, fam, seed in lib + baselines + replicas:
            if (cid, fam, seed) in replicas:
                bank.reinit(cid, seed)                           # seeded init of its own, as scripts/run.py train_extras
            losses = B.train_candidate(model, bank, cid, fam, seed, m["splits"]["T"], str(cs), str(lab_root),
                                       steps=a.steps, batch=4, lr=5e-3, crop=64, short_choices=(64, 80), log_every=0)
            bank.save_candidate(cid, str(out / f"{cid}.pt"), meta={"family": fam, "SYNTHETIC": True})
    x = torch.from_numpy(img_v).permute(2, 0, 1).float()[None]
    with torch.no_grad():
        bank.activate("photo_s0"); a1 = model.logits(x)
        bank.activate("blur_s0"); b1 = model.logits(x)
        bank.activate("photo_s0"); a2 = model.logits(x)
        bank.activate(None); z = model.logits(x)
    checks["candidate_changes_output"] = not torch.equal(a1, ref)
    checks["switch_A_B_A_equal"] = bool(torch.equal(a1, a2))
    checks["reset_noop_equal_base"] = bool(torch.equal(z, ref))
    checks["candidates_differ"] = not torch.equal(a1, b1)
    # mixtures: weight 1 reproduces the candidate, weight 0 the base, 0.5 is something else
    bank.define_mixture("photo_full", {"photo_s0": 1.0}); bank.define_mixture("photo_zero", {"photo_s0": 0.0})
    bank.define_mixture("joint_half", {"joint_s0": 0.5})
    bank.define_mixture("uniform", {c: 0.25 for c, _, _ in lib})
    with torch.no_grad():
        bank.activate("photo_full"); mf = model.logits(x)
        bank.activate("photo_zero"); mz = model.logits(x)
        bank.activate("joint_half"); mh = model.logits(x)
        bank.activate("joint_s0"); mj = model.logits(x)
        bank.activate("photo_s0"); a3 = model.logits(x)
        bank.activate(None)
    checks["mixture_weight_1_equals_candidate"] = bool(torch.allclose(mf, a1, atol=1e-5))
    checks["mixture_weight_0_equals_base"] = bool(torch.allclose(mz, ref, atol=1e-5))
    checks["mixture_half_is_in_between"] = bool(not torch.allclose(mh, mj, atol=1e-4) and not torch.allclose(mh, ref, atol=1e-4))
    checks["single_candidate_unchanged_by_mixtures"] = bool(torch.equal(a3, a1))
    checks["replica_differs_from_twin"] = not torch.equal(
        bank.candidate_state("photo_s1")[names[0] + ".A"], bank.candidate_state("photo_s0")[names[0] + ".A"])
    h_before = B.AdapterBank.candidate_state(bank, "photo_s0")
    from mmhg.adapters import state_hash
    checks["save_load_hash_roundtrip"] = bank.load_candidate("photo_s0", str(out / "photo_s0.pt")) == state_hash(h_before)

    # probes / signatures
    xs = []
    for iid in m["splits"]["P"]:
        im, _ = B.load_pair(str(cs), str(lab_root), iid)
        xs.append(torch.from_numpy(im[:, :64].copy()).permute(2, 0, 1).float())
    batches = [torch.stack(xs[i:i + 8]) for i in range(0, len(xs), 8)]
    ext = toy_extractor(model)
    sigs = {c: P.build_signature(ext, bank.activate, c, batches) for c, _, _ in lib + baselines}
    P.save_signatures(str(out / "signatures.npz"), sigs, {"SYNTHETIC": True, "probe_order_hash": m["probe_order_hash"]})
    sig_noop = P.build_signature(ext, lambda c: bank.activate(None), "photo_s0", batches)
    checks["noop_signature_zero_shift"] = bool(np.allclose(sig_noop["signature"][:16], 0))
    checks["signature_dim"] = int(sigs["photo_s0"]["signature"].shape[0])

    # (e) utilities and E1
    table = UtilityTable(7)

    def predict(cid, img):
        bank.activate(cid)
        return B.predict(model, img)

    roles = [("0", "library")] + [(c, "library") for c, _, _ in lib] + [(c, "baseline") for c, _, _ in baselines]
    with SourceOnlyGuard([str(tgt)]):
        for split in ("R", "V"):
            for variant in ("clean", "shift:mixed"):
                def images():
                    for iid in m["splits"][split]:
                        im, lb = B.load_pair(str(cs), str(lab_root), iid)
                        im, lb = _variant_image(iid, im, lb, variant, 7)
                        yield iid, M.sequence_of(iid), im, lb
                collect(table, images(), roles, predict, split, variant, run_id=f"SYNTHETIC-{split}-{variant}")
    # extras: seed replica and mixtures on V only, in a table of their own (never in the oracle library)
    extra = UtilityTable(7)
    xroles = [(c, "replica") for c, _, _ in replicas] + [("uniform", "mixture"), ("joint_half", "mixture")]
    with SourceOnlyGuard([str(tgt)]):
        for variant in ("clean", "shift:mixed"):
            def images_v():
                for iid in m["splits"]["V"]:
                    im, lb = B.load_pair(str(cs), str(lab_root), iid)
                    im, lb = _variant_image(iid, im, lb, variant, 7)
                    yield iid, M.sequence_of(iid), im, lb
            collect(extra, images_v(), xroles, predict, "V", variant, run_id=f"SYNTHETIC-extra-{variant}")
    bank.activate(None)
    table.save(str(out / "utilities"), meta={"SYNTHETIC": True})
    extra.save(str(out / "utilities_extra"), meta={"SYNTHETIC": True})
    t2 = UtilityTable.load(str(out / "utilities"))
    x2 = UtilityTable.load(str(out / "utilities_extra"))
    checks["utility_table_roundtrip"] = len(t2.rows) == len(table.rows) and t2.matrix_left("V", "clean") is not None
    fams = {c: f for c, f, _ in lib + baselines + replicas}
    from mmhg import transforms as TF
    for v in ("clean", "shift:mixed"):
        cond = {r["image_id"]: TF.mixed_family(r["image_id"]) for r in t2.rows} if v == "shift:mixed" else None
        res = e1.analyse(t2, v, n_boot=200, class_names=M.CS7_NAMES, conditions=cond)
        res["extras"] = e1.analyse_extras(t2, x2, v, fams, n_boot=200, class_names=M.CS7_NAMES)
        e1.write(res, str(out / f"e1_{v.replace(':', '_')}"), synthetic=True)
        checks[f"e1_{v}_decision_SYNTHETIC"] = res["decision"]
        checks[f"e1_{v}_noise_control_available"] = bool(res["split_half"]["available"])
        checks[f"e1_{v}_extras_reported"] = bool("photo_s1" in res["extras"]["replicas"] and
                                                 {"uniform", "joint_half"} <= set(res["extras"]["mixtures"]))
    checks["e1_shift_condition_level_reported"] = "condition_level" in res
    try:
        _variant_image("x/y", img_v, lab_v, "shift:haze", 0); checks["reserve_family_blocked"] = False
    except ValueError:
        checks["reserve_family_blocked"] = True

    bank.remove()
    with torch.no_grad():
        checks["remove_restores_base"] = bool(torch.equal(model.logits(x), ref))

    must_true = [k for k, v in checks.items() if isinstance(v, bool)]
    failed = [k for k in must_true if not checks[k]]
    checks["SYNTHETIC"] = True
    checks["failed"] = failed
    (out / "smoke_checks.json").write_text(json.dumps(checks, indent=1))
    print(json.dumps(checks, indent=1))
    if failed:
        sys.exit(f"SMOKE FAILED: {failed}")
    print("SMOKE OK (synthetic, toy model — not a scientific result)")


if __name__ == "__main__":
    main()
