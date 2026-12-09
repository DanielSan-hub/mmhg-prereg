#!/usr/bin/env python
"""Known-answer checks of mmhg/conventions.py and of the masked loss of scripts/convenzioni.py (CPU, seconds):
  * hierarchies: the dataset hierarchy in the 19-class vocabulary, the rotated control (no group stays under its
    parent), the text hierarchy (nearest seen name);
  * carved-out mass and completion: one child gets all of c_s, several children share it in proportion to q;
  * per_image: the six confusion matrices equal a direct numpy computation, the histograms count every pixel;
  * auroc_hist equals the exact pairwise AUROC of the binned values (ties count one half);
  * the masked loss: equal to the official loss with no ignore pixel; with ignore pixels, the sum over the labelled
    pixels over the official normaliser; no gradient on ignored pixels; all-ignore batch gives 0 with a graph;
    installation refuses a module whose F is not torch.nn.functional or that has two loss calls;
  * the store saves, resumes and refuses another setup;
  * summarize + verdict on data built so that completion must win (VIVA), must not (MORTA), and the two
    intermediate readings.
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
from mmhg.evaluation import confusion  # noqa: E402
from mmhg.manifest import CS19_NAMES as NAMES19, CS7_NAMES as NAMES7  # noqa: E402

SEEN = [NAMES19.index(n) for n in NAMES7]


def check_hierarchies():
    h = CV.hierarchy_indices(NAMES19)
    assert {NAMES19[p] for p in h} == {"person", "car", "vegetation", "building"}
    assert all(p in SEEN for p in h) and not any(c in SEEN for ch in h.values() for c in ch)
    carved = sorted(c for ch in h.values() for c in ch)
    orphans = sorted(NAMES19.index(n) for n in CV.ORPHANS)
    assert sorted(carved + orphans + SEEN) == list(range(19)), "seen + carved + orphans = the 19 classes"
    r = CV.rotated(h, NAMES19)
    assert sorted(c for ch in r.values() for c in ch) == carved
    for p, ch in h.items():
        assert not set(ch) & set(r.get(p, [])), f"rotation leaves children of {NAMES19[p]} under it"
    try:
        CV.rotated(h, NAMES19, {"person": "person", "vegetation": "building", "building": "car", "car": "vegetation"})
        raise AssertionError("a rotation that keeps a group under its parent must be refused")
    except ValueError:
        pass
    E = np.eye(19)
    E[NAMES19.index("rider")] = E[NAMES19.index("person")] * 0.9 + 0.1 * E[NAMES19.index("rider")]
    E[NAMES19.index("terrain")] = E[NAMES19.index("road")] * 0.8 + 0.2 * E[NAMES19.index("terrain")]
    t = CV.text_hierarchy(NAMES19, SEEN, E)
    assert NAMES19.index("rider") in t[NAMES19.index("person")]
    assert NAMES19.index("terrain") in t[NAMES19.index("road")]
    assert sorted(c for ch in t.values() for c in ch) == [i for i in range(19) if i not in SEEN]
    print("hierarchies: ok")


def check_complete():
    C, H, W = 5, 2, 3
    g = torch.Generator().manual_seed(0)
    q = torch.rand(C, H, W, generator=g)
    k = torch.rand(C, H, W, generator=g)
    hier = {0: [1], 2: [3, 4]}
    c = CV.carved_mass(q, k, [0, 2])
    assert torch.allclose(c[0], (k[0] - q[0]).clamp_min(0)) and (c[2] >= 0).all()
    z = CV.complete(q, c, hier)
    assert torch.allclose(z[0], q[0]) and torch.allclose(z[2], q[2]), "parents unchanged"
    assert torch.allclose(z[1], q[1] + c[0]), "one child: all of the carved-out mass"
    share = q[3] / (q[3] + q[4])
    assert torch.allclose(z[3], q[3] + c[2] * share) and torch.allclose(z[4], q[4] + c[2] * (1 - share))
    assert torch.allclose((z[3] + z[4]) - (q[3] + q[4]), c[2]), "several children: the mass is shared, not copied"
    assert torch.allclose(CV.complete(q, c, {}), q)
    print("carved-out mass and completion: ok")


def check_per_image():
    C, H, W = 19, 6, 8
    g = torch.Generator().manual_seed(1)
    q = torch.rand(C, H, W, generator=g)
    k = torch.rand(C, H, W, generator=g)
    lab = torch.randint(0, C, (H, W), generator=g).to(torch.uint8)
    lab[0, :4] = 255
    h = CV.hierarchy_indices(NAMES19)
    hiers = {"CC": h, "CC_testo": {SEEN[0]: [NAMES19.index("pole")]}, "CC_scambiato": CV.rotated(h, NAMES19)}
    hp = sorted(h)
    cms, hist = CV.per_image(q, k, lab, hiers, hp, C)
    assert cms.shape == (len(CV.COLUMNS), C, C) and hist.shape == (len(hp), C, CV.NB)
    ln = lab.numpy()
    preds = {"O": q.argmax(0), "K": k.argmax(0), "MEDIA": (q + k).argmax(0)}
    cpar = {p: (k[p] - q[p]).clamp_min(0) for p in set(hp) | set(hiers["CC_testo"])}
    for name in ("CC", "CC_testo", "CC_scambiato"):
        z = q.clone()
        for p, ch in hiers[name].items():
            tot = q[ch].sum(0)
            for u in ch:
                z[u] = q[u] + cpar[p] * (q[u] / tot if len(ch) > 1 else 1.0)
        preds[name] = z.argmax(0)
    for j, name in enumerate(CV.COLUMNS):
        assert (cms[j] == confusion(preds[name].numpy(), ln, C)).all(), name
    nvalid = int((ln != 255).sum())
    assert (hist.sum(axis=(1, 2)) == nvalid).all(), "every labelled pixel in one bin of each parent's histogram"
    for j, p in enumerate(hp):
        cp = cpar[p].numpy()
        for cls in range(C):
            m = ln == cls
            b = np.where(cp[m] <= CV.ZERO, 0, np.clip(np.ceil(np.clip(cp[m], 0, 1) * (CV.NB - 1)), 1, CV.NB - 1))
            assert (np.bincount(b.astype(int), minlength=CV.NB) == hist[j, cls]).all()
    try:
        CV.per_image(q, k[:, :-1], lab, hiers, hp, C)
        raise AssertionError("shape mismatch must be refused")
    except ValueError:
        pass
    print("per image: ok")


def check_auroc():
    rng = np.random.default_rng(0)
    for _ in range(20):
        a = rng.integers(0, 12, rng.integers(1, 60))
        b = rng.integers(0, 12, rng.integers(1, 60))
        exact = np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b])
        got = CV.auroc_hist(np.bincount(a, minlength=12), np.bincount(b, minlength=12))
        assert abs(got - exact) < 1e-12, (got, exact)
    assert np.isnan(CV.auroc_hist(np.zeros(5), np.ones(5)))
    print("auroc from histograms: ok")


def check_masked_loss():
    import convenzioni as CONV
    F = torch.nn.functional
    proxy = CONV.MaskedBCE(F)
    g = torch.Generator().manual_seed(2)
    B_, H, W, C = 2, 5, 7, 4
    out = torch.randn(B_, H, W, C, generator=g, dtype=torch.float64)
    lab = torch.randint(0, C, (B_, H, W), generator=g)
    tgt = F.one_hot(lab, C).double()
    ref = F.binary_cross_entropy_with_logits(out, tgt)
    assert torch.allclose(proxy.binary_cross_entropy_with_logits(out, tgt), ref), "no ignore pixel: official value"
    lab[0, :2] = 255
    lab[1, 3:, 4:] = 255
    mask = lab != 255
    tgt = torch.zeros_like(out)
    tgt[mask] = F.one_hot(lab[mask], C).double()
    o = out.clone().requires_grad_(True)
    loss = proxy.binary_cross_entropy_with_logits(o, tgt)
    want = F.binary_cross_entropy_with_logits(out[mask], tgt[mask], reduction="sum") / out.numel()
    assert torch.allclose(loss, want)
    loss.backward()
    assert (o.grad[~mask] == 0).all(), "ignored pixels get no gradient"
    o2 = out.clone().requires_grad_(True)
    F.binary_cross_entropy_with_logits(o2, tgt).backward()
    assert torch.allclose(o.grad[mask], o2.grad[mask]), "a labelled pixel's gradient is the official one"
    assert proxy.calls == 2 and proxy.pixels == 2 * B_ * H * W and proxy.kept == B_ * H * W + int(mask.sum())
    o3 = out.clone().requires_grad_(True)
    z = proxy.binary_cross_entropy_with_logits(o3, torch.zeros_like(out))
    assert float(z.detach()) == 0.0 and z.requires_grad
    z.backward()
    for bad in ((out, tgt[..., :-1]), (out[0], tgt[0])):
        try:
            proxy.binary_cross_entropy_with_logits(*bad)
            raise AssertionError("bad shapes must be refused")
        except RuntimeError:
            pass
    try:
        proxy.binary_cross_entropy_with_logits(out, tgt, reduction="sum")
        raise AssertionError("extra arguments must be refused")
    except RuntimeError:
        pass
    try:
        proxy.binary_cross_entropy_with_logits(out, tgt * 2)
        raise AssertionError("targets that are not one-hot must be refused")
    except RuntimeError:
        pass
    assert proxy.interpolate is F.interpolate, "every other function is the real one"
    with tempfile.TemporaryDirectory() as d:
        sys.path.insert(0, d)
        (Path(d) / "conv_mod_ok.py").write_text(
            "from torch.nn import functional as F\n\ndef loss(o, t):\n    return F.binary_cross_entropy_with_logits(o, t)\n")
        (Path(d) / "conv_mod_two.py").write_text(
            "from torch.nn import functional as F\n\ndef a(o, t):\n    return F.binary_cross_entropy_with_logits(o, t)\n"
            "\ndef b(o, t):\n    return F.binary_cross_entropy_with_logits(o, t)\n")
        (Path(d) / "conv_mod_other.py").write_text("F = None\n\ndef loss(o, t):\n    return F.binary_cross_entropy_with_logits(o, t)\n")
        p = CONV.install_masked_bce("conv_mod_ok")
        mod = sys.modules["conv_mod_ok"]
        assert mod.F is p and CONV.install_masked_bce("conv_mod_ok") is p, "installing twice keeps one proxy"
        mod.loss(out, tgt)
        assert p.calls == 1
        CONV.remove_masked_bce("conv_mod_ok")
        assert mod.F is F
        for name in ("conv_mod_two", "conv_mod_other"):
            try:
                CONV.install_masked_bce(name)
                raise AssertionError(f"{name} must be refused")
            except RuntimeError:
                pass
        sys.path.remove(d)
    print("masked loss: ok")


def check_store():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "V_clean"
        st = CV.Store(p, 3, 2, {"variant": "clean"})
        cms = np.arange(len(CV.COLUMNS) * 9).reshape(len(CV.COLUMNS), 3, 3)
        hist = np.ones((2, 3, CV.NB), np.int64)
        st.add("a", "g1", cms, hist); st.add("b", "g2", cms * 2, hist)
        st.save()
        st2 = CV.Store(p, 3, 2, {"variant": "clean"})
        assert st2.has("a") and st2.has("b") and not st2.has("c")
        arr = st2.arrays(["b", "a"])
        assert (arr["cms"][0] == cms * 2).all() and arr["groups"] == ["g2", "g1"]
        assert json.loads(p.with_suffix(".json").read_text())["n"] == 2
        try:
            CV.Store(p, 3, 2, {"variant": "shift:mixed"})
            raise AssertionError("a store written with another setup must be refused")
        except SystemExit:
            pass
        try:
            st2.add("c", "g", cms[:, :2], hist)
            raise AssertionError("wrong shapes must be refused")
        except ValueError:
            pass
    print("store: ok")


def _synthetic(n_img=24, gain=True, mech=True, seed=0):
    """Per-image arrays where completion moves carved-out pixels from the parent to the right child (gain) and the
    carved-out mass is high on children and low on parents (mech)."""
    rng = np.random.default_rng(seed)
    C = 19
    hp = sorted(CV.hierarchy_indices(NAMES19))
    col = {n: j for j, n in enumerate(CV.COLUMNS)}
    cms = np.zeros((n_img, len(CV.COLUMNS), C, C), np.int64)
    hist = np.zeros((n_img, len(hp), C, CV.NB), np.int64)
    h = CV.hierarchy_indices(NAMES19)
    parent_of = {c: p for p, ch in h.items() for c in ch}
    for i in range(n_img):
        for cls in range(C):
            n = 4000 + int(rng.integers(0, 400))
            for j in range(len(CV.COLUMNS)):
                cms[i, j, cls, cls] = n
            if cls in parent_of:
                p = parent_of[cls]
                lost = int(n * 0.6)
                for name in CV.COLUMNS:          # O: 60% of a child's pixels go to its parent
                    back = int(lost * 0.7) if (gain and name == "CC") else 0
                    cms[i, col[name], cls, cls] = n - lost + back
                    cms[i, col[name], cls, p] = lost - back
            for j, p in enumerate(hp):
                hi = mech and cls in h[p]
                b = rng.integers(60, 100, size=1000) if hi else rng.integers(0, 40, size=1000)
                hist[i, j, cls] = np.bincount(b, minlength=CV.NB)
    groups = [f"seq{i % 8}" for i in range(n_img)]
    return {"ids": [f"im{i}" for i in range(n_img)], "groups": groups, "cms": cms, "hist": hist}, hp


def check_verdict():
    arr, hp = _synthetic()
    s = CV.summarize(arr, NAMES19, SEEN, hp, n_boot=200)
    assert s["deltas"]["CC-O"]["delta"] > 1 and s["deltas"]["CC-O"]["lo"] > 0
    assert s["groups"]["CC"]["ritagliate (9)"] > s["groups"]["O"]["ritagliate (9)"]
    assert abs(s["groups"]["CC"]["viste (7)"] - s["groups"]["O"]["viste (7)"]) < 20
    med = CV.median_auroc(s)
    assert med["median"] > 0.9, med
    v = CV.verdict(s, s)
    assert v["verdict"] == "VIVA", v
    arr0, _ = _synthetic(gain=False, mech=False, seed=1)
    s0 = CV.summarize(arr0, NAMES19, SEEN, hp, n_boot=200)
    assert CV.verdict(s0, s0)["verdict"] == "MORTA"
    arr1, _ = _synthetic(gain=False, mech=True, seed=2)
    s1 = CV.summarize(arr1, NAMES19, SEEN, hp, n_boot=200)
    s1["deltas"]["CC-O"] = {"delta": 0.3, "lo": -0.1, "hi": 0.7}   # small positive gain, mechanism there
    assert CV.verdict(s1, s1)["verdict"] == "MECCANISMO SÌ, REGOLA NO"
    arr2, _ = _synthetic(gain=True, mech=False, seed=3)
    s2 = CV.summarize(arr2, NAMES19, SEEN, hp, n_boot=200)
    for k in s2["auroc"]:
        s2["auroc"][k]["auroc_vs_genitore"] = 0.7           # between the two thresholds
    assert CV.verdict(s2, s2)["verdict"] == "GRIGIA"
    meta = {"commit": "abc", "O_sha": "1" * 64, "K_sha": "2" * 64, "rule_sha": "r", "frac_ignored": 0.2,
            "base_O": {"miou7_V": 70.0}, "base_K": {"miou7_V": 69.5},
            "hierarchies": {"CC_testo": {"person": ["rider"]}}, "incomplete": []}
    summ = {"clean": s, "shift:mixed": s}
    md = CV.report_md(summ, v, NAMES19, SEEN, meta)
    short = CV.short_md(summ, v, NAMES19, SEEN, meta)
    assert "VIVA" in md and "VIVA" in short and "person → rider" in short
    assert len(short.splitlines()) <= 45, len(short.splitlines())
    print("summarize, verdict, report: ok")


if __name__ == "__main__":
    check_hierarchies()
    check_complete()
    check_per_image()
    check_auroc()
    check_masked_loss()
    check_store()
    check_verdict()
    print("tests/test_conventions.py: all ok")
