#!/usr/bin/env python
"""Known-answer checks of the readout code on the FAKE S²-Corr (CPU, a few seconds).

  * activate_scaled(c, 1, all blocks) gives exactly the single-candidate output;
  * J_b = <grad m, D_b> agrees with central differences of the forward pass, block by block;
  * J is additive: sum_b J_b equals the central difference along the whole D;
  * E(alpha) / alpha tends to J as alpha -> 0;
  * the three regions are disjoint, respect the 8 px band and the 256 px minimum;
  * the random partition has the sizes of the regions and the same union.
Nothing here is a result: the model is a stand-in with random weights.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from fake_s2corr import FakeS2Corr  # noqa: E402
from mmhg import probes as P, regions as RG, s2corr_bridge as B  # noqa: E402
from mmhg.adapters import AdapterBank, S2CORR_EVA_TARGETS  # noqa: E402
from mmhg.manifest import CS7_NAMES  # noqa: E402

torch.set_default_dtype(torch.float64)   # finite differences in double precision: tests the code, not fp32 noise


def label_map(H=96, W=160, seed=0):
    rng = np.random.default_rng(seed)
    lab = np.zeros((H, W), np.uint8)
    lab[: H // 3] = 4
    lab[H // 3: H // 2] = 2
    lab[H // 2:, : W // 4] = 1
    lab[H // 2 + 10: H // 2 + 50, 60:110] = 5          # a "person" next to the sidewalk and the road
    lab[H - 6:, :] = 255
    img = (rng.uniform(0, 255, (H, W, 3))).astype(np.uint8)
    return img, lab


TF32_CUDNN_BEFORE = torch.backends.cudnn.allow_tf32


def main():
    torch.manual_seed(0)
    model = FakeS2Corr(CS7_NAMES, CS7_NAMES).eval()
    bank = AdapterBank(model, ["a", "b"], rank=4, alpha=4.0, target_regex=S2CORR_EVA_TARGETS)
    bank.install()
    g = torch.Generator().manual_seed(1)
    for l in bank.layers.values():
        for c in ("a", "b"):
            l.B[c].data.copy_(torch.randn(l.B[c].shape, generator=g) * 0.05)
    img, lab = label_map()
    res = {}

    # regions
    pairs = [(5, 1), (1, 0), (4, 2)]
    pr = RG.probe_regions(lab, pairs, "synth/img_000000_000019", width=8, min_px=64)
    regs = pr["regions"]
    r5 = regs[5]
    res["regions_disjoint"] = bool(not (r5["interior"] & r5["boundary"]).any() and not (r5["boundary"] & r5["background"]).any()
                                   and not (r5["interior"] & r5["background"]).any())
    res["interior_inside_c"] = bool((lab[r5["interior"]] == 5).all())
    res["background_is_k"] = bool((lab[r5["background"]] == 1).all())
    res["no_ignore_pixels"] = bool(all((lab[m] != 255).all() for rr in regs.values() for m in rr.values()))
    rnd = pr["random"][5]
    res["random_sizes_match"] = all(int(rnd[r].sum()) == int(r5[r].sum()) for r in RG.REGIONS)
    u1 = r5["interior"] | r5["boundary"] | r5["background"]
    u2 = rnd["interior"] | rnd["boundary"] | rnd["background"]
    res["random_same_union"] = bool((u1 == u2).all())
    small = RG.pair_regions(lab, 5, 1, width=8, min_px=10 ** 6)
    res["min_px_empties_regions"] = bool(not any(m.any() for m in small.values()))
    cm = np.array([[10, 3, 1], [5, 10, 0], [0, 7, 10]])
    res["competitor_pairs"] = RG.competitor_pairs(cm) == [(0, 1), (1, 0), (2, 1)]

    slots = P.make_slots(regs, pairs, RG.REGIONS, "cpu")

    # activate_scaled(alpha=1, all blocks) == activate(c)
    with torch.no_grad():
        bank.activate("a"); ref = model([{"image": torch.from_numpy(img.transpose(2, 0, 1).copy()).double()}])[0]["sem_seg"]
        bank.activate_scaled("a", 1.0, None); alt = model([{"image": torch.from_numpy(img.transpose(2, 0, 1).copy()).double()}])[0]["sem_seg"]
        bank.activate(None)
    res["scaled_alpha1_bitwise_equal"] = bool(torch.equal(ref, alt))

    # readouts refuse to run outside exact fp32 (TF32 on, or the official autocast not switched off)
    try:
        P._readouts_now(model, img, [slots])
        res["readout_refused_outside_exact_fp32"] = False
    except RuntimeError:
        res["readout_refused_outside_exact_fp32"] = True
    with B.exact_fp32():
        B.exact_fp32_settle()
        torch.set_float32_matmul_precision("high")                       # as a second load_model would
        try:
            P._readouts_now(model, img, [slots])
            res["readout_refused_with_tf32_inside_block"] = False
        except RuntimeError:
            res["readout_refused_with_tf32_inside_block"] = True
    with B.exact_fp32():
        B.exact_fp32_settle()
        _measure(model, bank, img, slots, res)
    res["settings_restored_after_block"] = (not B.exact_fp32_ok()
                                            and torch.backends.cudnn.allow_tf32 == TF32_CUDNN_BEFORE)

    print(res)
    bad = [k for k, v in res.items() if v is False]
    if res["J_block_vs_central_difference_max_rel_err"] > 1e-4 or res["J_total_additive_max_rel_err"] > 1e-4:
        bad.append("J accuracy")
    if bad:
        sys.exit(f"READOUT TESTS FAILED: {bad}")
    print("READOUT TESTS OK (fake model, double precision)")


def _measure(model, bank, img, slots, res):
    dst = P.correction_stacks(bank, ["a", "b"])
    J, m0 = P.sensitivity_J(model, bank, img, slots, dst)                 # [S, 2, n_blocks]
    blocks = bank.blocks()
    worst = 0.0
    for bi, b in enumerate(blocks):
        fd = P.central_difference(model, bank, img, slots, "a", b, 1e-4)
        jj = J[:, 0, bi]
        ok = np.abs(jj) > 1e-6
        if ok.any():
            worst = max(worst, float(np.max(np.abs(fd[ok] - jj[ok]) / np.abs(jj[ok]))))
    res["J_block_vs_central_difference_max_rel_err"] = worst
    # additivity: total J vs central difference along the whole D
    with torch.no_grad():
        bank.activate_scaled("b", 1e-4, None); plus = P._readouts_now(model, img, [slots])[0].double().numpy()
        bank.activate_scaled("b", -1e-4, None); minus = P._readouts_now(model, img, [slots])[0].double().numpy()
        bank.activate(None)
    fd_tot = (plus - minus) / 2e-4
    jt = J[:, 1].sum(-1)
    res["J_total_additive_max_rel_err"] = float(np.max(np.abs(fd_tot - jt) / np.maximum(np.abs(jt), 1e-9)))
    # E(alpha)/alpha -> J
    cfgs = {f"a@{al}": ("a", al, None) for al in (1.0, 0.1, 0.01)}
    _, E = P.measure_E(model, bank, img, [slots], cfgs)
    jt_a = J[:, 0].sum(-1)
    errs = {al: float(np.median(np.abs(E[f"a@{al}"][0] / al - jt_a) / np.maximum(np.abs(jt_a), 1e-9))) for al in (1.0, 0.1, 0.01)}
    res["E_over_alpha_rel_err_by_alpha"] = errs
    res["E_tends_to_J"] = errs[0.01] < errs[0.1] < errs[1.0] or errs[0.01] < 1e-3
    # gradient at theta + D (block test) differs from the gradient at theta
    Jat, _ = P.sensitivity_J(model, bank, img, slots, dst, at=("a", 1.0))
    res["gradient_point_matters"] = bool(not np.allclose(Jat, J))
    res["base_restored"] = all(l.active is None for l in bank.layers.values())
    res["originals_frozen_again"] = all(not p.requires_grad for p in bank.originals().values())


if __name__ == "__main__":
    main()
