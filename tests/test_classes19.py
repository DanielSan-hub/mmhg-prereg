#!/usr/bin/env python
"""Known-answer checks of mmhg/classes19.py on small synthetic arrays (CPU, a few seconds):
  * class_stats and confusion_t agree with a direct numpy computation;
  * the router takes each class's score from its assigned candidate and refuses an incomplete assignment;
  * the assignments chosen on R: oracle and seen-only by IoU, text transfer to the nearest seen class,
    entropy with its eligibility rule, ties to the base;
  * the per-image store saves, resumes and refuses a store written with other columns or adapters;
  * analyse + reading on data built so that routing must win: the routed segmentation beats the best fixed
    candidate and the reading says so; with no difference it does not.
Nothing here is a result."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mmhg import classes19 as K  # noqa: E402
from mmhg.evaluation import confusion  # noqa: E402


def check_stats_and_confusion():
    g = torch.Generator().manual_seed(0)
    C, H, W = 5, 7, 9
    p = torch.rand(C, H, W, generator=g)
    pred = p.argmax(0)
    s = K.class_stats(p)
    pn, prn = p.numpy().astype(np.float64), pred.numpy()
    q = pn / pn.sum(0, keepdims=True)
    ent = -(q * np.log(q)).sum(0) / np.log(C)
    for c in range(C):
        m = prn == c
        assert s[0, c] == m.sum()
        assert np.isclose(s[1, c], ent[m].sum(), atol=1e-5)
        assert np.isclose(s[2, c], pn[c][m].sum(), atol=1e-5)
        assert np.isclose(s[3, c], pn[c].sum(), atol=1e-4)
    lab = torch.randint(0, C, (H, W), generator=g)
    lab[0, :3] = 255
    assert (K.confusion_t(pred, lab, C) == confusion(prn, lab.numpy(), C)).all()
    print("stats and confusion: ok")


def check_router():
    C, H, W = 4, 3, 6
    p0 = torch.full((C, H, W), 0.1); p0[3] = 0.5                         # base: class 3 everywhere
    pa = torch.zeros(C, H, W); pa[0] = 0.9; pa[1] = 0.1                  # a: class 0 everywhere
    pb = torch.zeros(C, H, W); pb[1] = 0.95; pb[2] = 0.5; pb[3] = 0.2    # b: class 1 on the left half ...
    pb[1, :, 3:] = 0.92; pb[2, :, 3:] = 0.99                              # ... class 2 on the right half
    r = K.Router({"mix": ["a", "b", "a", "a"], "all_a": ["a"] * 4, "f": ["0", "0", "0", "a"]})
    assert r.columns == ["mix", "mix+claim", "all_a", "all_a+claim", "f", "f+claim"]
    r.start(); r.feed("0", p0); r.feed("a", pa); r.feed("b", pb)
    out = r.preds()
    assert (out["mix"] == 1).all(), "score routing: class 1 from b (0.95 / 0.92) beats class 0 from a (0.9)"
    assert (out["mix+claim"][:, :3] == 1).all() and (out["mix+claim"][:, 3:] == 0).all(), \
        "claim: b claims class 1 only where its own argmax is 1 (left half); a claims class 0 elsewhere"
    assert (out["all_a"] == 0).all() and (out["all_a+claim"] == 0).all()
    assert (out["f+claim"] == 3).all(), "nobody claims: the base's prediction is kept"
    r.start(); r.feed("a", pa)
    try:
        r.preds()
        raise AssertionError("an assignment with classes never fed must be refused")
    except RuntimeError:
        pass
    print("router: ok")


def _cm_from(n_img, tp_rate, C, n=1000, seed=0, dump=None):
    """Per-image confusion matrices [n_img, C, C] with a given fraction of correct pixels per class. The errors
    of class c go to class `dump` when given (then the IoU of every other class is exactly its rate), else to c+1."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_img, C, C), np.int64)
    for i in range(n_img):
        for c in range(C):
            k = rng.binomial(n, tp_rate[c])
            out[i, c, c] = k
            out[i, c, dump if dump is not None and c != dump else (c + 1) % C] += n - k
    return out


def check_assignments():
    C, J, n = 5, 3, 10                     # class 4 receives every error: the IoU of classes 0..3 is their rate
    seen = [0, 1]
    # candidate x better on class 0, y better on class 3 (unseen); classes 1 and 2: exact ties (base kept)
    rates = np.array([[0.6, 0.7, 0.5, 0.4, 0.5], [0.8, 0.7, 0.5, 0.4, 0.5], [0.6, 0.7, 0.5, 0.9, 0.5]])
    cms = np.stack([_cm_from(n, rates[j], C, seed=j, dump=4) for j in range(J)], 1)
    cms[:, :, 1] = cms[:, :1, 1]
    cms[:, :, 2] = cms[:, :1, 2]
    stats = np.zeros((n, J, 4, C))
    stats[:, :, 0] = 5000                                                # pixels predicted per class
    stats[:, :, 1] = 5000 * np.array([[0.5, 0.5, 0.5, 0.5, 0.5], [0.4, 0.5, 0.6, 0.5, 0.5],
                                      [0.5, 0.5, 0.5, 0.3, 0.5]])
    stats[:, 1, 0, 2] = 2000                                             # x shrinks class 2 below half: not eligible
    stats[:, 1, 1, 2] = 2000 * 0.1
    emb = np.array([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0], [0.1, 0.9, 0.1], [0, 0, 1]], float)   # 2 ~ 0, 3 ~ 1
    a = K.choose_assignments(cms, stats, ["0", "x", "y"], seen, emb)["routes"]
    assert a["oracle_R"][:4] == ["x", "0", "0", "y"], a["oracle_R"]
    assert a["seen_R"] == ["x", "0", "0", "0", "0"], a["seen_R"]
    assert a["seen_R_text"][:4] == ["x", "0", "x", "0"], a["seen_R_text"]
    assert a["entropy_R"] == ["x", "0", "0", "y", "0"], a["entropy_R"]
    print("assignments: ok")


def check_block():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "R_clean"
        b = K.Block(p, ["0", "a"], 2, 3, {"hashes": {"a": "h1"}})
        b.add("img1", "g1", np.ones((2, 3, 3)), np.zeros((2, 4, 3)))
        b.save()
        b2 = K.Block(p, ["0", "a"], 2, 3, {"hashes": {"a": "h1"}})
        assert b2.has("img1") and not b2.has("img2")
        b2.add("img2", "g2", 2 * np.ones((2, 3, 3)), np.zeros((2, 4, 3)))
        b2.save()
        arr = K.Block(p, ["0", "a"], 2, 3, {"hashes": {"a": "h1"}}).arrays(["img2", "img1"])
        assert arr["ids"] == ["img2", "img1"] and arr["cms"][0, 0, 0, 0] == 2
        for cols, meta in ((["0", "b"], {"hashes": {"a": "h1"}}), (["0", "a"], {"hashes": {"a": "h2"}})):
            try:
                K.Block(p, cols, 2, 3, meta)
                raise AssertionError("a store written with other columns or adapters must be refused")
            except SystemExit:
                pass
    print("block: ok")


def _split(n_img, J, C, routes_better, seed):
    """Confusion matrices of the candidates and of one route: candidate j is good only on class j-1;
    the route is good on every class (it takes each class from its good candidate)."""
    base = np.full(C, 0.6)
    rates = [base] + [np.where(np.arange(C) == j - 1, 0.9, 0.55) for j in range(1, J)]
    cms = [_cm_from(n_img, r, C, seed=seed + j, dump=C - 1) for j, r in enumerate(rates)]
    rr = np.where(np.arange(C) < J - 1, 0.9, 0.6) if routes_better else base
    return np.stack(cms, 1), _cm_from(n_img, rr, C, seed=seed + 99, dump=C - 1)


def check_analyse_and_reading():
    C, J, n = 6, 4, 60
    names = [f"c{i}" for i in range(C)]
    seen = [0, 1, 2]
    cands = ["0", "a", "b", "c"]
    for better in (True, False):
        cR, _ = _split(n, J, C, True, 0)
        cV, route = _split(n, J, C, better, 100)
        stats = np.ones((n, J, 4, C))
        R = {"ids": [f"r{i}" for i in range(n)], "groups": [f"r{i}" for i in range(n)], "cands": cands,
             "cols": cands, "cms": cR, "stats": stats}
        cols = cands + ["oracle_R", "seen_R"]
        V = {"ids": [f"v{i}" for i in range(n)], "groups": [f"v{i}" for i in range(n)], "cands": cands,
             "cols": cols, "cms": np.concatenate([cV, route[:, None], route[:, None]], 1), "stats": stats}
        asg = {"routes": {"oracle_R": ["a", "b", "c", "0", "0", "0"], "seen_R": ["a", "b", "c", "0", "0", "0"]}}
        res = K.analyse(R, V, asg, names, seen, n_boot=300)
        rd = K.reading({"shift:mixed": res, "clean": res})
        d = res["routes"]["oracle_R"]["vs_fixed_R"]
        if better:
            assert d["delta"] > 5 and d["lo"] > 0, d
            assert rd["verdict"] == "SEGNALE DI METODO", rd
            assert res["gain_R_vs_V"]["all"]["spearman"] > 0.5
        else:
            assert d["delta"] < 0.5, d
            assert rd["verdict"] != "SEGNALE DI METODO", rd
    print("analyse and reading: ok")


def check_textinterp():
    sys.path.insert(0, str(ROOT / "tests"))
    from fake_s2corr import FakeSW
    from mmhg import s2corr_bridge as B, textside as T
    names = ["road", "car", "truck"]
    torch.manual_seed(0); ref = FakeSW(names, names).eval()
    torch.manual_seed(0); base = FakeSW(names, names).eval()
    with torch.no_grad():
        base.sem_seg_head.predictor.clip_model.text.in_proj_weight.add_(0.3)
    pr = B.predictor_of(base)
    w0 = pr.clip_model.text.in_proj_weight.detach().clone()
    ti = T.TextInterp(base, {n: p.detach() for n, p in B.predictor_of(ref).clip_model.named_parameters()})
    assert ti.names == ["text.in_proj_weight"], ti.names
    own = pr.get_text_embeds(names, pr.prompt_templates, pr.clip_model, None, cache_key="x"); pr.cache.clear()
    pre = B.predictor_of(ref).get_text_embeds(names, pr.prompt_templates, B.predictor_of(ref).clip_model, None, cache_key="x")
    E = {T.expert_id(l): ti.embeds(names, l) for l in T.LAMBDAS}
    assert torch.equal(E["0"], own) and torch.equal(E["t0"], pre), "the ends must be exact"
    assert torch.equal(pr.clip_model.text.in_proj_weight, w0) and not pr.cache, "weights and cache restored"
    assert not torch.allclose(E["t0.5"], own) and not torch.allclose(E["t0.5"], pre)
    img = (np.random.default_rng(0).random((64, 128, 3)) * 255).astype(np.uint8)
    s_base = B.scores(base, img); pr.cache.clear()
    ti.inject(E["t0"]); s_pre = B.scores(base, img); ti.reset()
    assert not torch.allclose(s_base, s_pre), "injected embeddings must change the prediction"
    ti.inject(E["0"]); assert torch.equal(B.scores(base, img), s_base); ti.reset()
    M_ = T.mix(E, ["0", "t0", "t0.5"])
    assert torch.equal(M_[0], E["0"][0]) and torch.equal(M_[1], E["t0"][1]) and torch.equal(M_[2], E["t0.5"][2])
    r = T.with_priors({"a": ["0"] * 3}, 3, [0])
    assert r["prior_u0"] == ["0", "t0", "t0"] and r["prior_u0.5"] == ["0", "t0.5", "t0.5"]
    print("text interpolation: ok")


def check_novelty():
    C, n = 6, 60
    cands = ["0", "a"]
    base = _cm_from(n, np.full(C, 0.6), C, seed=1, dump=C - 1)
    good = _cm_from(n, np.where(np.arange(C) < 3, 0.9, 0.6), C, seed=2, dump=C - 1)
    for better, expect in ((good, True), (base, False)):
        cols = cands + ["seen_R", "seen_R_text", "entropy_R"]
        V = {"cols": cols, "cands": cands, "groups": [f"g{i}" for i in range(n)], "fixed": "0",
             "cms": np.stack([base, base, base, better, base], 1)}
        r = K.novelty(V, ("seen_R",), "", n_boot=300)
        assert r["new_part_holds"] is expect, r
        assert r["routes"]["entropy_R"]["new_part_holds"] is False
    print("novelty: ok")


def main():
    check_novelty()
    check_textinterp()
    check_stats_and_confusion()
    check_router()
    check_assignments()
    check_block()
    check_analyse_and_reading()
    print("CLASSES19 TESTS OK")


if __name__ == "__main__":
    main()
