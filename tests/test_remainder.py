#!/usr/bin/env python
"""Known-answer checks of mmhg/remainder.py (CPU, seconds):
  * the rule on hand-made pixels: a pixel moves to the best new class only where remainder x share beats the best
    seen score; no pixel ever moves to a seen class; the dose 0.5 moves fewer pixels than the rule;
  * per_image: every stored column equals the argmax of its definition written out in full (rule values, offset on
    the logits, hard rejection, alignment), the base column is the official argmax, the moved-pixel counts and the
    two histograms count what they say;
  * alignment: a known shift of the seen logits is recovered from the histograms, b = 0 for the source itself
    and for a set where the seen classes only cover less of the scene;
  * calibration images: constant step over the sorted list;
  * the store saves, resumes and refuses another setup;
  * the vectorised bootstrap gives the numbers of evaluation.conf_group_bootstrap; miou_many equals CV.miou;
    miou7 ignores the new classes' pixels;
  * choices on R, summarize, the mean over the adverse sets, the verdict in each of its readings and the reading
    of the text mix, on data built for each case.
Nothing here is a result."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))

from mmhg import conventions as CV  # noqa: E402
from mmhg import remainder as RM  # noqa: E402
from mmhg.evaluation import conf_group_bootstrap, confusion  # noqa: E402
from mmhg.manifest import CS19_NAMES as NAMES19, CS7_NAMES as NAMES7  # noqa: E402

SEEN = [NAMES19.index(n) for n in NAMES7]
NEW = [c for c in range(19) if c not in SEEN]
COLS = RM.columns()


def _scores(rng, H=24, W=40, C=19, sharp=3.0):
    """Random sigmoid scores with a few confident regions (so that every column has pixels on both sides)."""
    z = torch.from_numpy(rng.normal(-2.0, sharp, size=(C, H, W))).float()
    return torch.sigmoid(z)


def check_rule_by_hand():
    seen = [0]
    # three pixels, classes: 0 seen, 1 and 2 new
    p = torch.tensor([[0.30, 0.60, 0.30],        # seen
                      [0.20, 0.20, 0.05],        # new 1
                      [0.05, 0.05, 0.20]]).reshape(3, 1, 3)
    q = RM.rule_scores(p, seen)
    # pixel 0: rest 0.7, U 0.25, share of new 1 = 0.8 -> 0.56 > 0.30: moves to class 1
    # pixel 1: rest 0.4 -> 0.32 < 0.60: stays; pixel 2: rest 0.7, share of new 2 = 0.8 -> 0.56: moves to class 2
    assert torch.allclose(q[1, 0], torch.tensor([0.56, 0.32, 0.14]), atol=1e-6), q[1]
    assert q.argmax(0).flatten().tolist() == [1, 0, 2]
    assert torch.equal(q[0], p[0]), "seen scores never change"
    assert bool((q[1:] >= p[1:]).all()), "a new class never loses score"
    assert RM.rule_scores(p, seen, dose=0.5).argmax(0).flatten().tolist() == [0, 0, 0], "half the dose: 0.28 < 0.30"
    lab = torch.tensor([[1, 0, 2]])
    r = RM.per_image(p, lab, seen)
    k = COLS.index(RM.RULE_COL)
    assert r["cms"][0].trace() == 1 and r["cms"][k].trace() == 3
    assert r["flips"][k, 0].tolist() == [0, 2, 0] and r["flips"][k, 1].sum() == 0
    # scores that already sum to more than one: no remainder, nothing moves
    p2 = torch.tensor([[0.7], [0.5], [0.1]]).reshape(3, 1, 1)
    assert torch.equal(RM.rule_scores(p2, seen), p2)
    # without the maximum a new class holds only the remainder: a pixel can go back to the seen class
    p4 = torch.tensor([[0.6], [0.7], [0.05]]).reshape(3, 1, 1)
    assert RM.rule_scores(p4, seen).argmax(0).item() == 1 and RM.rule_scores(p4, seen, keep_max=False).argmax(0).item() == 0
    r4 = RM.per_image(p4, torch.tensor([[0]]), seen)
    assert r4["flips"][COLS.index("puro"), 1].tolist() == [1, 0, 0] and r4["flips"][COLS.index(RM.RULE_COL)].sum() == 0
    assert r4["cms"][COLS.index("puro")][0, 0] == 1 and r4["cms"][COLS.index(RM.RULE_COL)][0, 1] == 1
    # no new score at all: nothing to hand the remainder to
    p3 = torch.tensor([[0.2], [0.0], [0.0]]).reshape(3, 1, 1)
    assert RM.rule_scores(p3, seen).argmax(0).item() == 0
    # equal (saturated) scores: the base column is the official argmax whatever side wins the tie
    p5 = torch.full((19, 1, 4), 0.01)
    ix = NAMES19.index
    p5[ix("car"), 0, 0] = 1.0; p5[ix("truck"), 0, 0] = 1.0            # seen and new tied: the official argmax is car
    p5[ix("wall"), 0, 1] = 1.0; p5[ix("sky"), 0, 1] = 1.0             # new and seen tied: wall
    p5[ix("truck"), 0, 2] = 0.7; p5[ix("bus"), 0, 2] = 0.7            # two new classes tied
    p5[ix("road"), 0, 3] = 0.7; p5[ix("car"), 0, 3] = 0.7             # two seen classes tied
    lab5 = torch.tensor([[ix("truck"), ix("wall"), ix("bus"), ix("car")]])
    r5 = RM.per_image(p5, lab5, SEEN)
    assert np.array_equal(r5["cms"][0], confusion(p5.argmax(0).numpy(), lab5.numpy().astype(np.int64), 19))
    assert np.array_equal(r5["cms"][COLS.index(RM.RULE_COL)], r5["cms"][0]), "no remainder where a seen score is 1"
    print("rule by hand: ok")


def _direct(p, seen, name, b):
    """The prediction of a column from its definition, without the shortcuts of per_image."""
    C = p.shape[0]
    is_new = torch.ones(C, dtype=torch.bool); is_new[seen] = False
    z = RM.logit_t(p)
    kind, _, val = name.partition("@")
    if name == "base":
        return p.argmax(0)
    if kind == "resto" and val:
        return torch.maximum(p, RM.rule_scores(p, seen, dose=float(val))).argmax(0)
    if kind == "scost":
        return (z + float(val) * is_new[:, None, None].float()).argmax(0)
    if kind == "rifiuto":
        S = p[seen].sum(0)
        pu = p.clone(); pu[seen] = -1.0
        return torch.where((S < float(val)) & ~is_new[p.argmax(0)], pu.argmax(0), p.argmax(0))
    if name == "puro":
        return RM.rule_scores(p, seen, keep_max=False).argmax(0)
    pb = p.clone()
    pb[seen] = torch.sigmoid(z[seen] + b)
    if name == "base_al":
        zb = z.clone(); zb[seen] += b
        return zb.argmax(0)
    assert name == "resto_al"
    zb = RM.logit_t(RM.rule_scores(pb, seen)); zs = z.clone(); zs[seen] += b
    # the rule on the shifted scores; where it changes nothing the decision is the shifted argmax on the logits
    return torch.where(RM.rule_scores(pb, seen).argmax(0) == pb.argmax(0), zs.argmax(0), zb.argmax(0))


def check_per_image():
    rng = np.random.default_rng(0)
    for trial, b in enumerate((0.0, 0.0, 1.3, -0.7)):
        p = _scores(rng, sharp=2.0 + trial)
        lab = torch.from_numpy(rng.integers(0, 19, size=p.shape[1:])).long()
        lab[rng.random(p.shape[1:]) < 0.15] = 255
        r = RM.per_image(p, lab, SEEN, b=b)
        assert r["cms"].shape == (len(COLS), 19, 19) and r["flips"].shape == (len(COLS), 2, 3)
        base = p.argmax(0)
        n_diff = 0
        for k, name in enumerate(COLS):
            pred = _direct(p, SEEN, name, b)
            want = confusion(pred.numpy(), lab.numpy().astype(np.int64), 19)
            assert np.array_equal(r["cms"][k], want), f"column {name} (b = {b})"
            is_new = torch.ones(19, dtype=torch.bool); is_new[SEEN] = False
            grp = torch.where(lab == 255, torch.tensor(2), is_new[lab.clamp(max=18)].long())
            to_new = is_new[pred] & ~is_new[base]
            to_seen = ~is_new[pred] & is_new[base]
            assert r["flips"][k, 0].tolist() == [int((to_new & (grp == g)).sum()) for g in range(3)], name
            assert r["flips"][k, 1].tolist() == [int((to_seen & (grp == g)).sum()) for g in range(3)], name
            n_diff += int((pred != base).sum())
        assert n_diff > 0, "the test image must move some pixels"
        if b == 0.0:
            assert np.array_equal(r["cms"][COLS.index("resto_al")], r["cms"][COLS.index(RM.RULE_COL)])
            assert np.array_equal(r["cms"][COLS.index("base_al")], r["cms"][0])
        k = COLS.index(RM.RULE_COL)
        assert r["flips"][k, 1].sum() == 0, "the rule never moves a pixel to a seen class"
        assert all(r["flips"][COLS.index(f"resto@{g:g}"), 0].sum() <= r["flips"][COLS.index(f"resto@{h:g}"), 0].sum()
                   for g, h in zip(RM.PI_GRID[:-1], RM.PI_GRID[1:])), "more dose, more pixels moved"
        # histograms
        assert r["hm"].sum() == lab.numel() and np.array_equal(r["hm"], RM.hist_m(p, SEEN))
        ls = RM.logit_t(p[SEEN].max(0).values)
        assert r["hm"][RM.NBM // 2:].sum() == int((ls >= 0).sum()), "bin NBM/2 starts at logit 0 (score 0.5)"
        S = p[SEEN].sum(0)
        valid = lab != 255
        is_new_lab = torch.zeros_like(valid); is_new_lab[valid] = torch.tensor([int(x) in NEW for x in lab[valid]])
        half = RM.NBS // 2
        assert r["hs"][0].sum() == int((valid & ~is_new_lab).sum()) and r["hs"][1].sum() == int(is_new_lab.sum())
        assert r["hs"][2].sum() == int((~valid).sum())
        assert r["hs"][1, :half].sum() == int((is_new_lab & (S < 0.5)).sum())
        lost = is_new_lab & torch.tensor(np.isin(base.numpy(), SEEN))
        assert r["hs"][3].sum() == int(lost.sum()) and r["hs"][3, :half].sum() == int((lost & (S < 0.5)).sum())
    try:
        RM.per_image(p, lab[:-1], SEEN)
        raise AssertionError("mismatched shapes must be refused")
    except ValueError:
        pass
    print("per_image (every column against its definition, moved pixels, histograms): ok")


def check_alignment():
    rng = np.random.default_rng(1)
    # like the real scores: a confident mode (pixels given to a seen class) and an unlabelled mode far below 0
    ls = torch.from_numpy(np.concatenate([rng.normal(5.0, 1.0, size=180000), rng.normal(-5.0, 1.0, size=20000)])).float()
    src = RM._hist_m(ls).numpy()
    conf = RM.mean_confidence(src)
    direct = float(ls[ls >= 0].clamp(max=8.0).double().mean())
    assert abs(conf - direct) < 0.06, (conf, direct)              # bin centres: within half a bin
    assert abs(RM.frac_confident(src) - float((ls >= 0).double().mean())) < 1e-9
    assert RM.align_shift(src, conf) == 0.0, "the source needs no shift"
    for true_b in (1.0, 0.35, -0.6):
        tgt = RM._hist_m(ls - true_b).numpy()                     # the target's seen logits dropped by true_b
        b = RM.align_shift(tgt, conf)
        assert abs(b - true_b) < 0.05, (b, true_b)
    # the seen classes cover less of the scene but are as sure as before: no shift (the first design failed here)
    less_cover = torch.cat([ls, torch.from_numpy(rng.normal(-5.0, 1.0, size=20000)).float()])
    assert RM.frac_confident(RM._hist_m(less_cover).numpy()) < RM.frac_confident(src) - 0.05
    assert abs(RM.align_shift(RM._hist_m(less_cover).numpy(), conf)) < 0.01
    # saturated scores (logit above the cap) count as the cap
    sat = RM._hist_m(torch.full((1000,), 13.8)).numpy()
    assert abs(RM.mean_confidence(sat) - (8.0 - RM.M_W / 2)) < 1e-9
    barely = RM._hist_m(torch.from_numpy(rng.normal(0.3, 0.05, size=50000)).float()).numpy()
    assert RM.align_shift(barely, conf) == RM.RULE["align_clip"] and RM.align_shift(sat, 0.3) == -RM.RULE["align_clip"], "clipped"
    assert RM.align_shift(RM._hist_m(ls - 30).numpy(), conf) == 0.0, "no confident pixel: nothing to compare"
    assert RM.align_shift(np.zeros(RM.NBM), conf) == 0.0 and RM.align_shift(src, float("nan")) == 0.0
    ids = [f"c/{i:03d}" for i in range(500)]
    c = RM.calib_ids(ids[::-1], 64)
    assert len(c) == 64 and c[0] == ids[0] and c[-1] == ids[-1] and c == sorted(c)
    assert RM.calib_ids(ids[:10], 64) == ids[:10]
    print("alignment shift and calibration images: ok")


def check_store():
    rng = np.random.default_rng(2)
    p = _scores(rng)
    lab = torch.from_numpy(rng.integers(0, 19, size=p.shape[1:])).long()
    rec = RM.per_image(p, lab, SEEN)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "R"
        st = RM.Store(path, 19, {"set": "R", "b": 0.0})
        assert RM.stored_n(path) == 0 and not st.has("a/1")
        st.add("a/1", "a_0", rec); st.add("a/2", "a_0", rec); st.save()
        assert RM.stored_n(path) == 2
        st2 = RM.Store(path, 19, {"set": "R", "b": 0.0})
        assert st2.has("a/1") and st2.has("a/2") and len(st2) == 2
        st2.add("b/1", "b_0", rec); st2.save()
        arr = RM.Store(path, 19, {"set": "R", "b": 0.0}).arrays(["b/1", "a/1"])
        assert arr["ids"] == ["b/1", "a/1"] and arr["cms"].shape == (2, len(COLS), 19, 19)
        assert np.array_equal(arr["cms"][0], rec["cms"]) and arr["hs"].shape == (2, 4, RM.NBS)
        try:
            st2.add("a/1", "a_0", rec)
            raise AssertionError("a duplicate image must be refused")
        except ValueError:
            pass
        try:
            RM.Store(path, 19, {"set": "R", "b": 0.5})
            raise AssertionError("another setup must be refused")
        except SystemExit:
            pass
    print("store: ok")


def check_stats():
    rng = np.random.default_rng(3)
    n, C = 40, 19
    A = rng.integers(0, 50, size=(n, C, C)) + 30 * np.eye(C, dtype=int)
    Bm = rng.integers(0, 50, size=(n, C, C)) + 25 * np.eye(C, dtype=int)
    A[:, 16] = 0; Bm[:, 16] = 0                               # a class without ground truth is left out of the mean
    groups = [f"g{i % 9}" for i in range(n)]
    for classes in (range(C), SEEN, NEW):
        f = lambda m: CV.miou(m, classes)                     # noqa: E731
        want = conf_group_bootstrap(A, Bm, groups, f, n_boot=300, seed=0)
        got = RM.boot_delta([(RM.group_sums(A, groups), RM.group_sums(Bm, groups))], classes, n_boot=300, seed=0)
        for k in ("delta", "lo", "hi"):
            assert abs(want[k] - got[k]) < 1e-9, (k, want[k], got[k])
        assert abs(RM.miou_many(A.sum(0)[None], classes)[0] - f(A.sum(0))) < 1e-9
    two = RM.boot_delta([(RM.group_sums(A, groups), RM.group_sums(Bm, groups))] * 2, range(C), n_boot=300, seed=0)
    one = RM.boot_delta([(RM.group_sums(A, groups), RM.group_sums(Bm, groups))], range(C), n_boot=300, seed=0)
    assert abs(two["delta"] - one["delta"]) < 1e-9 and abs(two["lo"] - one["lo"]) < 1e-9, "mean of equal pairs"
    # miou7: 2 seen classes (0, 1), 1 new class (2)
    cm = np.array([[80, 10, 10],        # seen 0: 80 right, 10 to seen 1, 10 to the new class
                   [5, 90, 5],
                   [40, 40, 20]])       # the new class's pixels: not evaluated with the 7-class labels
    want = np.mean([80 / (100 + 5), 90 / (100 + 10)]) * 100
    assert abs(RM.miou7(cm, [0, 1]) - want) < 1e-9
    print("bootstrap, miou_many, miou7: ok")


def _fake_arr(rng, n, base_new_recall, rule_gain, seen_cost=0.0, b=0.0, n_groups=12, gamma_gain=0.0):
    """Stored arrays of a set built so that the rule moves `rule_gain` of each new class's pixels from a seen class
    to the right new class and `seen_cost` of each seen class's pixels to a wrong new class."""
    C = 19
    K = len(COLS)
    cms = np.zeros((n, K, C, C), np.int64)
    px_seen, px_new = 4000, 400
    for i in range(n):
        for k, name in enumerate(COLS):
            kind, _, val = name.partition("@")
            dose = {"base": 0.0, "resto": float(val or 0), "resto_al": 1.0, "base_al": 0.0}.get(
                "resto" if kind == "resto" else name, 0.0)
            gain = rule_gain * min(dose, 1.0) - 0.3 * rule_gain * max(dose - 1.0, 0.0)
            cost = seen_cost * dose
            if kind == "scost":
                gain, cost = gamma_gain * float(val) / 4.0, 0.002 * max(float(val), 0.0)
            if kind == "rifiuto":
                gain, cost = 0.5 * rule_gain, 2 * seen_cost
            jit = rng.normal(0, 0.01)
            for s in SEEN:
                lost = int(px_seen * max(cost + 0.02 + 0.2 * jit, 0))
                cms[i, k, s, s] = px_seen - lost
                cms[i, k, s, NEW[(s + i) % len(NEW)]] = lost
            for u in NEW:
                right = int(px_new * float(np.clip(base_new_recall + gain + jit, 0, 1)))
                cms[i, k, u, u] = right
                cms[i, k, u, SEEN[u % len(SEEN)]] = px_new - right
    flips = np.zeros((n, K, 2, 3), np.int64)
    k = COLS.index(RM.RULE_COL)
    flips[:, k, 0, 1] = np.array([sum(cms[i, k, u, u] - cms[i, 0, u, u] for u in NEW) for i in range(n)]).clip(0)
    flips[:, k, 0, 0] = np.array([sum(cms[i, 0, s, s] - cms[i, k, s, s] for s in SEEN) for i in range(n)]).clip(0)
    hm = np.zeros((n, RM.NBM), np.int64); hm[:, 100] = 30000; hm[:, 60] = 3000
    hs = np.zeros((n, 4, RM.NBS), np.int64)
    hs[:, 0, 45] = len(SEEN) * px_seen; hs[:, 1, 10] = len(NEW) * px_new // 2; hs[:, 1, 40] = len(NEW) * px_new // 2
    hs[:, 3, 10] = 100; hs[:, 3, 40] = 300
    ids = [f"city{i % n_groups}/city{i % n_groups}_{i % n_groups:06d}_{i:06d}" for i in range(n)]
    return {"ids": ids, "groups": [f"city{i % n_groups}_{i % n_groups:06d}" for i in range(n)], "cols": list(COLS),
            "meta": {"b": b}, "cms": cms, "flips": flips, "hm": hm, "hs": hs}


def check_choices_and_summary():
    rng = np.random.default_rng(4)
    arr = _fake_arr(rng, 60, 0.4, 0.10, seen_cost=0.001, gamma_gain=0.04)
    ch = RM.choices_on_R(arr, NAMES19, SEEN)
    assert ch["gate"]["pass"] and ch["gate"]["delta"] > 2.0, ch["gate"]
    assert ch["dose_R"]["col"] == RM.RULE_COL, ch["dose_R"]                 # built to peak at the rule
    assert ch["scost_R"]["value"] > 0 and ch["scost_budget"]["value"] > 0
    assert abs(ch["f_src"] - 30000 / 33000) < 1e-9 and abs(ch["conf_src"] - 2.05) < 1e-9   # bin 100 holds 2.0-2.1
    s = RM.summarize(arr, NAMES19, SEEN, ch, n_boot=200, seed=0)
    assert s["n_images"] == 60 and set(s["groups"]) == set(RM.display_columns(ch))
    d = s["deltas"]["resto"]
    assert d["lo"] > 0 and abs(d["delta"] - ch["gate"]["delta"]) < 1e-9
    assert s["deltas_new"]["resto"]["delta"] > s["deltas_seen"]["resto"]["delta"]
    assert s["ceilings"]["dose"]["value"] == 1.0 and abs(s["ceilings"]["dose"]["delta"] - d["delta"]) < 1e-9
    assert abs(s["mechanism"]["new_below_half"] - 50.0) < 1e-9 and abs(s["mechanism"]["of_which_below_half"] - 25.0) < 1e-9
    assert s["mechanism"]["auroc"] > 0.7 and s["moved"]["to_seen"] == 0 and 0 < s["moved"]["new_right"] <= 100.0
    assert abs(sum(s["moved"][g] for g in RM.FLIP_GROUPS) - 100.0) < 1e-6
    # a rule that does nothing fails the gate
    flat = _fake_arr(rng, 60, 0.4, 0.0)
    assert not RM.choices_on_R(flat, NAMES19, SEEN)["gate"]["pass"]
    print("choices on R and summary: ok")
    return ch


def _world(rng, clean_gain, shift_gain, al_gain=None, seen_cost=0.0, r_gain=0.10):
    ch = RM.choices_on_R(_fake_arr(rng, 60, 0.4, r_gain, gamma_gain=0.02), NAMES19, SEEN)
    arrs = {"R": _fake_arr(rng, 60, 0.4, r_gain, gamma_gain=0.02),
            "val": _fake_arr(rng, 80, 0.4, clean_gain, seen_cost=seen_cost),
            "val_shift": _fake_arr(rng, 80, 0.3, shift_gain)}
    for a in RM.ADVERSE_SETS:
        arrs[a] = _fake_arr(rng, 40, 0.3, shift_gain)
    if al_gain is not None:                                  # the aligned column gets its own gain under shift
        k, kb = COLS.index("resto_al"), COLS.index(RM.RULE_COL)
        for name in ["val_shift"] + RM.ADVERSE_SETS:
            better = _fake_arr(rng, len(arrs[name]["ids"]), 0.3, al_gain)
            arrs[name]["cms"][:, k] = better["cms"][:, kb]
    summ = {n: RM.summarize(a, NAMES19, SEEN, ch, n_boot=200, seed=0) for n, a in arrs.items()}
    adv = RM.adverse_mean(arrs, NAMES19, SEEN, ch, n_boot=200, seed=0)
    return ch, arrs, summ, adv


def check_verdict():
    rng = np.random.default_rng(5)
    ch, arrs, summ, adv = _world(rng, 0.10, 0.08)
    assert set(adv) >= {"resto", "resto_al", "base_al"} and adv["resto"]["lo"] > 0
    v = RM.verdict(summ, adv, ch, True)
    assert v["verdict"] == "TIENE" and v["fresh"] and v["clean_set"] == "val" and all(v["checks"].values()), v
    # without the fresh data the same numbers are development only
    dev = {k: s for k, s in summ.items() if k not in RM.STAGE_B}
    v = RM.verdict(dev, adv, ch, False)
    assert v["verdict"].startswith("SOLO SVILUPPO: TIENE") and not v["fresh"] and v["clean_set"] == "R", v
    # fresh stores present but stage B not declared complete: still development
    assert RM.verdict(summ, adv, ch, False)["verdict"].startswith("SOLO SVILUPPO")
    ch, arrs, summ, adv = _world(rng, 0.10, -0.03, al_gain=0.06)
    assert RM.verdict(summ, adv, ch, True)["verdict"] == "TIENE CON ALLINEAMENTO"
    ch, arrs, summ, adv = _world(rng, 0.10, -0.03)
    assert RM.verdict(summ, adv, ch, True)["verdict"] == "TIENE SOLO IN PULITO"
    ch, arrs, summ, adv = _world(rng, 0.012, 0.012)
    v = RM.verdict(summ, adv, ch, True)
    assert v["verdict"] == "PICCOLA" and 0 < summ["val"]["deltas"]["resto"]["delta"] < 1.0, v
    ch, arrs, summ, adv = _world(rng, 0.10, 0.08, seen_cost=0.03)
    assert summ["val"]["deltas"]["resto"]["delta"] >= 1.0 and summ["val"]["deltas_seen"]["resto"]["lo"] < -0.5
    assert RM.verdict(summ, adv, ch, True)["verdict"] == "PICCOLA", "a gain paid by the seen classes does not pass"
    ch, arrs, summ, adv = _world(rng, 0.0, 0.0)
    assert RM.verdict(summ, adv, ch, True)["verdict"] == "NON TIENE"
    ch, arrs, summ, adv = _world(rng, 0.10, 0.08, r_gain=0.0)
    dev = {k: s for k, s in summ.items() if k not in RM.STAGE_B}
    assert RM.verdict(dev, adv, ch, False)["verdict"] == "FERMA SU R"
    assert RM.verdict(summ, adv, ch, True)["verdict"].startswith("INCOERENTE")
    assert RM.verdict({}, {}, ch, False)["verdict"] == "INCOMPLETA"
    # the adverse mean needs the four sets with the same images
    assert RM.adverse_mean({k: arrs[k] for k in RM.ADVERSE_SETS[:3]}, NAMES19, SEEN, ch, n_boot=50) == {}
    print("verdict: ok")


def check_text_and_report():
    rng = np.random.default_rng(6)
    ch, arrs, summ, adv = _world(rng, 0.10, 0.08)
    text = {}
    for name, gain in (("val", 0.04), ("val_shift", 0.04), ("V_night", 0.0)):
        t = _fake_arr(rng, len(arrs[name]["ids"]), 0.4 if name == "val" else 0.3, 0.10)
        for k in range(len(COLS)):                           # the text mix adds `gain` of recall to every column
            for u in NEW:
                moved = (t["cms"][:, k, u, SEEN[u % len(SEEN)]] * gain).astype(np.int64)
                t["cms"][:, k, u, u] += moved
                t["cms"][:, k, u, SEEN[u % len(SEEN)]] -= moved
        t["ids"], t["groups"] = arrs[name]["ids"], arrs[name]["groups"]
        text[name] = RM.summarize_text(t, arrs[name], NAMES19, SEEN, n_boot=200, seed=0)
    assert text["val"]["deltas"]["testo-base"]["lo"] > 0
    tr = RM.text_reading(text)
    assert tr["verdict"] == "CONFERMATA" and tr["adds"] is True, tr
    assert RM.text_reading({"V_night": text["V_night"]})["verdict"] == "NON MISURATA SUI DATI FRESCHI"
    try:
        RM.summarize_text({**arrs["val"], "ids": arrs["val"]["ids"][::-1]}, arrs["val"], NAMES19, SEEN, n_boot=20)
        raise AssertionError("different images must be refused")
    except ValueError:
        pass
    ver = RM.verdict(summ, adv, ch, True)
    meta = {"commit": "abc", "O_sha": "o" * 16, "rule_sha": "r" * 16, "banner": None, "warnings": [],
            "cross_check": [{"set": "V pulito", "images": 4, "frac_moved": 0.0, "miou_here": 54.33, "miou_classi19": 54.33}],
            "opening": {"opened_at": "2026-12-11 08:00:00 UTC"}, "fresh_note": None, "text_note": None}
    short = RM.short_md(summ, adv, ver, text, tr, ch, NAMES19, SEEN, meta)
    lines = short.strip().splitlines()
    assert lines[0] == "Regola del resto · verdetto: TIENE" and len(lines) <= 40, len(lines)
    assert "val pulito (dati freschi)" in short and "media delle 4 condizioni" in short and "CONFERMATA" in short
    assert "pixel diversi 0.000%" in short and "Cityscapes val aperta il 2026-12-11" in short
    full = RM.report_md(summ, adv, ver, text, tr, ch, NAMES19, SEEN, meta)
    assert RM.RULE_TEXT in full and "## V notte" in full and "## val alterato (dati freschi)" in full
    json.dumps({"s": summ, "a": adv, "v": ver, "t": text, "tr": tr, "c": ch})      # everything serialisable
    # stage A only: the block says why the fresh data are closed
    dev = {k: s for k, s in summ.items() if k not in RM.STAGE_B}
    meta2 = {**meta, "opening": None, "fresh_note": "Cityscapes val non ancora misurata", "text_note": "manca il file"}
    short2 = RM.short_md(dev, adv, RM.verdict(dev, adv, ch, False), {}, RM.text_reading({}), ch, NAMES19, SEEN, meta2)
    assert "SOLO SVILUPPO" in short2 and "Cityscapes val non ancora misurata" in short2 and "manca il file" in short2
    assert "R pulito" in short2.split("Riferimenti su ")[1][:10]
    print("text reading and report: ok")


def check_rule_record():
    r = RM.rule_record()
    json.dumps(r)
    assert r["columns"] == COLS and COLS[0] == "base" and RM.RULE_COL in COLS and RM.ALIGNED_COL in COLS
    assert len(set(COLS)) == len(COLS) and "rifiuto@0.5" in COLS
    assert set(RM.STAGE_A) == {"R", "V", *RM.ADVERSE_SETS} and RM.STAGE_B == ["val", "val_shift"]
    for word in ("FERMA SU R", "TIENE CON ALLINEAMENTO", "TIENE SOLO IN PULITO", "PICCOLA", "NON TIENE", "SOLO SVILUPPO",
                 "CONFERMATA"):
        assert word in RM.RULE_TEXT, word
    print("rule record: ok")


if __name__ == "__main__":
    check_rule_by_hand()
    check_per_image()
    check_alignment()
    check_store()
    check_stats()
    check_choices_and_summary()
    check_verdict()
    check_text_and_report()
    check_rule_record()
    print("tests/test_remainder.py: all ok")
