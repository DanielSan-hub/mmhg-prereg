#!/usr/bin/env python
"""Known-answer checks of mmhg/degrees.py (CPU, seconds):
  * degree 1 is the registered remainder rule: the columns base and resto are remainder.per_image's base and resto@1;
  * a hand-made image: which pixels are fixed, which names enter the description, what each column gives to the
    pixels that are not fixed (the method, the version without the second pass, the two that keep the shares,
    the ceiling), and the counts kept for the mechanism;
  * a model whose scores do not depend on the names asked gives gradi = gradi_punteggi, ridiviso =
    ridiviso_punteggi and quota = filtro; one whose scores do depend on them changes only the columns that use
    the second pass;
  * the side the rule chose is kept: a winner that is not described gives way to the best described class of its
    side, and stays where the description has no class of that side;
  * fixed pixels never change, in any column; the oracle never gives a pixel that is not fixed to an absent class;
  * a description with fewer than two names, or with all of them, leaves degree 1 as it is and asks nothing;
  * the minimum area and the threshold do what they say; the second pass is asked with sorted class indices and
    its shape is checked;
  * the store saves, resumes and refuses another setup;
  * the gate, the summary, the mean over the adverse sets, the verdict in each of its readings and the size of the
    block to paste, on data built for each case.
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

from mmhg import degrees as DG  # noqa: E402
from mmhg import remainder as RM  # noqa: E402
from mmhg.manifest import CS19_NAMES as NAMES19, CS7_NAMES as NAMES7  # noqa: E402

SEEN = [NAMES19.index(n) for n in NAMES7]
NEW = [c for c in range(19) if c not in SEEN]
COLS = DG.columns()
K = {n: i for i, n in enumerate(COLS)}
I = {n: i for i, n in enumerate(NAMES19)}
ST = {n: i for i, n in enumerate(DG.STAT)}


def _random(seed, H=32, W=48, sharp=3.0):
    g = torch.Generator().manual_seed(seed)
    p = torch.sigmoid(sharp * torch.randn(19, H, W, generator=g) - 2.0)
    # blocks where one class is sure, so that pixels get fixed and names enter the description
    for k, c in enumerate([I["road"], I["car"], I["pole"], I["building"], I["bus"]]):
        y = 2 + 6 * k
        p[:, y:y + 4, 4:28] *= 0.05
        p[c, y:y + 4, 4:28] = 0.95
    lab = torch.randint(0, 19, (H, W), generator=g)
    lab[:3] = 255
    return p, lab


def _same(p):
    return lambda idx: p[idx]


def test_degree1_is_the_registered_rule():
    for seed in range(4):
        p, lab = _random(seed)
        mine = DG.per_image(p, lab, SEEN, _same(p), oracle=True)
        ref = RM.per_image(p, lab, SEEN)
        rc = RM.columns()
        assert np.array_equal(mine["cms"][K["base"]], ref["cms"][rc.index("base")])
        assert np.array_equal(mine["cms"][K["resto"]], ref["cms"][rc.index(RM.RULE_COL)])
    # and decide() on the full vocabulary is the argmax of the rule's values where that argmax is unique
    p, lab = _random(9)
    is_new = torch.ones(19, dtype=torch.bool); is_new[SEEN] = False
    pred, val, base = DG.decide(p, is_new)
    q = RM.rule_scores(p, SEEN)
    top2 = q.topk(2, 0).values
    uniq = top2[0] > top2[1]
    assert torch.equal(pred[uniq], q.argmax(0)[uniq]) and torch.allclose(val, q.max(0).values)
    assert torch.equal(base, p.argmax(0))


def _hand():
    """8 x 100 pixels in bands of columns (800 pixels, so 0.02% is one pixel and 0.1% is one pixel too):
      A 0:30   road sure (0.9)                          fixed, road
      B 30:50  car sure (0.8)                           fixed, car
      C 50:70  pole by the remainder (seen 0.02 each, pole 0.3)   fixed, pole (0.86 x 0.3 / 0.311 = 0.83)
      D 70:90  road 0.2, truck 0.10, bus 0.09           not fixed; the rule says truck (0.7 x 0.1 / 0.19 = 0.37)
      E 90:100 road 0.45, sidewalk 0.40                 not fixed; the rule says road
    The description is road, car, pole. Truck, bus and sidewalk are not in it."""
    H, W = 8, 100
    p = torch.full((19, H, W), 1e-4)
    p[I["road"], :, 0:30] = 0.9
    p[I["car"], :, 30:50] = 0.8
    p[SEEN, :, 50:70] = 0.02
    p[I["pole"], :, 50:70] = 0.3
    p[I["road"], :, 70:90] = 0.2
    p[I["truck"], :, 70:90] = 0.10
    p[I["bus"], :, 70:90] = 0.09
    p[I["road"], :, 90:100] = 0.45
    p[I["sidewalk"], :, 90:100] = 0.40
    lab = torch.full((H, W), 255, dtype=torch.long)
    lab[:, 0:30] = I["road"]
    lab[:, 30:50] = I["car"]
    lab[:, 50:70] = I["pole"]
    lab[:, 70:80] = I["bus"]            # half of D is bus, half is road
    lab[:, 80:90] = I["road"]
    lab[:, 90:100] = I["sidewalk"]
    lab[0] = 255                        # a row that is not evaluated
    return p, lab


def _band(cm, gt):
    """Predicted classes of the pixels labelled gt, as {class name: count}."""
    return {NAMES19[c]: int(n) for c, n in enumerate(cm[gt]) if n}


def test_hand_made_image():
    p, lab = _hand()
    asked = []

    def second(idx):
        asked.append(list(idx))
        return p[idx]
    r = DG.per_image(p, lab, SEEN, second, oracle=True)
    cm = {n: r["cms"][K[n]] for n in COLS}
    desc = [NAMES19[c] for c in np.nonzero(r["desc"])[0]]
    assert desc == ["road", "pole", "car"], desc                  # in the order of the vocabulary
    truly = sorted(I[n] for n in ("road", "car", "pole", "bus", "sidewalk"))
    assert asked == [sorted(I[n] for n in desc), truly], asked           # sorted indices; the oracle asks its own
    # degree 1: the rule gives D to truck (wrong on both halves) and E to road
    assert _band(cm["resto"], I["bus"]) == {"truck": 70} and _band(cm["resto"], I["sidewalk"]) == {"road": 70}
    assert _band(cm["resto"], I["road"]) == {"road": 210, "truck": 70}
    assert _band(cm["base"], I["bus"]) == {"road": 70}
    # the method: the rule says "new" in D (truck); truck is not described, pole is the only described new class
    assert _band(cm["gradi"], I["bus"]) == {"pole": 70} and _band(cm["gradi"], I["road"]) == {"road": 210, "pole": 70}
    assert np.array_equal(cm["gradi"], cm["gradi_punteggi"])            # scores that do not depend on the names
    # the remainder shared among the described new names: the 0.8 of D goes whole to pole
    assert _band(cm["ridiviso"], I["bus"]) == {"pole": 70} and np.array_equal(cm["ridiviso"], cm["ridiviso_punteggi"])
    # the values of the rule kept as they were: pole holds 0.8 x 1e-4 / 0.19, road 0.2 wins
    assert _band(cm["filtro"], I["bus"]) == {"road": 70} and _band(cm["filtro"], I["road"]) == {"road": 280}
    assert np.array_equal(cm["quota"], cm["filtro"])
    # E: the rule says road, which is described: it stays in every version (sidewalk, not described, still counts
    # among the seen scores: remainder 0.15)
    for n in ("gradi", "gradi_punteggi", "ridiviso", "quota", "filtro"):
        assert _band(cm[n], I["sidewalk"]) == {"road": 70}, n
    # the ceiling: with bus and sidewalk among the names, D goes to bus (the only new name with a score there:
    # 0.8 x 0.09 / (0.09 + 1e-4) > 0.2) and E stays road
    assert _band(cm["tetto"], I["bus"]) == {"bus": 70} and _band(cm["tetto"], I["road"]) == {"road": 210, "bus": 70}
    assert _band(cm["tetto"], I["sidewalk"]) == {"road": 70}
    assert np.array_equal(cm["tetto"], cm["tetto_punteggi"])
    # fixed pixels are the three sure bands, whatever the column
    for n in COLS:
        assert _band(cm[n], I["car"]) == {"car": 140} and _band(cm[n], I["pole"]) == {"pole": 140}, n
    st = dict(zip(DG.STAT, r["stat"]))
    assert st["pixel"] == 800 and st["fermi"] == 8 * 70 and st["nomi"] == 3 and st["passaggio2"] == 1
    assert st["fermi_valutati"] == 7 * 70 and st["fermi_giusti"] == 7 * 70
    assert st["altri_valutati"] == 7 * 30 and st["altri_giusti"] == 0    # truck on bus/road, road on sidewalk
    assert st["cambiati"] == 7 * 20 and st["cambiati_giusti_prima"] == 0 and st["cambiati_giusti_dopo"] == 0
    assert st["dp_micro"] == 0


def test_a_seen_class_left_out_still_holds_its_pixels_back():
    """The remainder is 1 minus the scores of ALL the seen classes. With pole at 0.2 in band E (road 0.45, sidewalk
    0.40, sidewalk not in the description): the rule keeps road (S = 0.85) and so does every version of the filter.
    Forgetting sidewalk's score would hand the pixel to pole (S = 0.45, remainder 0.55 > 0.45): decide() without
    the scores of the classes left out shows it."""
    p, lab = _hand()
    p[I["pole"], :, 90:100] = 0.2
    r = DG.per_image(p, lab, SEEN, _same(p), oracle=False)
    cm = {n: r["cms"][K[n]] for n in COLS}
    for n in ("resto", "gradi", "gradi_punteggi", "ridiviso", "ridiviso_punteggi", "quota", "filtro"):
        assert _band(cm[n], I["sidewalk"]) == {"road": 70}, n
    assert not cm["tetto"].any() and not cm["tetto_punteggi"].any()        # no oracle asked: zeros
    idx = [I["road"], I["pole"], I["car"]]
    is_new = torch.tensor([False, True, False])
    naive = DG.decide(p[idx], is_new)[0]
    assert (naive[:, 90:100] == 1).all()                                   # pole
    kept = DG.decide(p[idx], is_new, extra_seen=p[I["sidewalk"]])[0]
    assert (kept[:, 90:100] == 0).all()                                    # road
    # the new classes left out: with their scores in the sum of the new ones the remainder is not shared again
    a = DG.decide(p[idx], is_new, extra_seen=p[I["sidewalk"]])[0][:, 70:90]
    b = DG.decide(p[idx], is_new, extra_seen=p[I["sidewalk"]], extra_new=p[I["truck"]] + p[I["bus"]])[0][:, 70:90]
    assert (a == 1).all() and (b == 0).all()


def test_the_side_the_rule_chose_is_kept():
    """Band F: person 0.45 alone (not sure enough to be fixed, so person is not described). The rule says person,
    a seen class: the method gives the best described seen class, never a new one; the two versions where only
    described names can win give pole. Without pole in the image the description has no
    new class: in band D the rule's truck stays truck, while the versions where only described names can win fall
    back to road."""
    p, lab = _hand()
    p[:, :, 90:100] = 1e-4
    p[I["person"], :, 90:100] = 0.45
    r = DG.per_image(p, lab, SEEN, _same(p), oracle=False)
    cm = {n: r["cms"][K[n]] for n in COLS}
    assert [NAMES19[c] for c in np.nonzero(r["desc"])[0]] == ["road", "pole", "car"]
    assert _band(cm["resto"], I["sidewalk"]) == {"person": 70}
    assert _band(cm["gradi"], I["sidewalk"]) == {"road": 70}             # equal scores of road and car: the first
    # where only described names can win, person's own score no longer competes and pole takes the pixel with
    # its part of the remainder (0.55 whole, or 0.55 / 12 in the pure filter, against road at 1e-4)
    assert _band(cm["ridiviso"], I["sidewalk"]) == {"pole": 70} and _band(cm["filtro"], I["sidewalk"]) == {"pole": 70}
    p, lab = _hand()
    p[:, :, 50:70] = 1e-4                                                 # no pole band: building sure instead
    p[I["building"], :, 50:70] = 0.9
    r = DG.per_image(p, lab, SEEN, _same(p), oracle=False)
    cm = {n: r["cms"][K[n]] for n in COLS}
    assert [NAMES19[c] for c in np.nonzero(r["desc"])[0]] == ["road", "building", "car"]
    assert _band(cm["resto"], I["bus"]) == {"truck": 70} and _band(cm["gradi"], I["bus"]) == {"truck": 70}
    assert np.array_equal(cm["gradi"], cm["resto"]) and r["stat"][ST["cambiati"]] == 0
    assert _band(cm["ridiviso"], I["bus"]) == {"road": 70} and _band(cm["filtro"], I["bus"]) == {"road": 70}


def test_second_pass_changes_only_what_uses_it():
    p, lab = _hand()

    def second(idx):                      # asked with fewer names, the model is surer of car in band D
        s = p[idx].clone()
        s[idx.index(I["car"]), :, 70:90] = 0.6
        return s
    a = DG.per_image(p, lab, SEEN, _same(p), oracle=False)
    b = DG.per_image(p, lab, SEEN, second, oracle=False)
    for n in ("base", "resto", "gradi_punteggi", "ridiviso_punteggi", "filtro", "punteggi@fermo0.3", "punteggi@area0.1"):
        assert np.array_equal(a["cms"][K[n]], b["cms"][K[n]]), n
    for n in ("gradi", "ridiviso", "quota"):                              # S = 0.8: remainder 0.2, car 0.6 wins
        assert _band(b["cms"][K[n]], I["bus"]) == {"car": 70}, n
    assert b["stat"][ST["dp_micro"]] > 0 and a["stat"][ST["dp_micro"]] == 0
    assert np.array_equal(a["desc"], b["desc"])


def test_fixed_pixels_never_change_and_oracle_respects_presence():
    some = torch.tensor([I[n] for n in ("road", "building", "sky", "car", "pole", "terrain", "bus", "bicycle")])
    for seed in range(4):
        p, lab = _random(seed)
        g = torch.Generator().manual_seed(100 + seed)
        lab = torch.where(lab == 255, lab, some[lab % len(some)])        # eight classes present, of both sides

        def second(idx, g=g):
            return (p[idx] * (0.5 + torch.rand(len(idx), 1, 1, generator=g))).clamp(0, 1)
        r = DG.per_image(p, lab, SEEN, second, oracle=True)
        is_new = torch.ones(19, dtype=torch.bool); is_new[SEEN] = False
        c1, v1, _ = DG.decide(p, is_new)
        anchor = (v1 >= DG.TAU) & (lab != 255)
        # the fixed pixels' part of every confusion matrix is the rule's
        ref = torch.bincount(lab[anchor] * 19 + c1[anchor], minlength=361).reshape(19, 19).numpy()
        assert anchor.any()
        for n in COLS:
            if n in ("base", "punteggi@fermo0.3", "punteggi@fermo0.7"):
                continue                                   # other thresholds fix other pixels
            assert (r["cms"][K[n]] - ref).min() >= 0, n
        present = set(torch.unique(lab[lab != 255]).tolist())
        for n in DG.ORACLE_COLS:
            loose = r["cms"][K[n]] - ref                   # the pixels that are not fixed
            assert set(np.nonzero(loose.sum(0))[0].tolist()) <= present, n


def test_description_too_small_or_complete_leaves_degree_1():
    H, W = 8, 50
    # one sure class only: one name, nothing to ask
    p = torch.full((19, H, W), 0.01)
    p[I["road"]] = 0.9
    lab = torch.full((H, W), I["road"], dtype=torch.long)
    calls = []
    r = DG.per_image(p, lab, SEEN, lambda idx: calls.append(idx) or p[idx], oracle=True)
    assert not calls and r["desc"].sum() == 1 and r["stat"][ST["passaggio2"]] == 0
    for n in COLS[1:]:
        assert np.array_equal(r["cms"][K[n]], r["cms"][K["resto"]]), n
    # all 19 sure somewhere: every name, nothing to restrict
    p = torch.full((19, 19, 20), 0.001)
    lab = torch.zeros((19, 20), dtype=torch.long)
    for c in range(19):
        p[c, c] = 0.9
        lab[c] = c
    calls = []
    r = DG.per_image(p, lab, SEEN, lambda idx: calls.append(idx) or p[idx], oracle=True)
    assert not calls and r["desc"].sum() == 19
    assert np.array_equal(r["cms"][K["gradi"]], r["cms"][K["resto"]])
    assert np.array_equal(r["cms"][K["tetto"]], r["cms"][K["resto"]])
    assert DG.usable(2, 19) and DG.usable(18, 19) and not DG.usable(1, 19) and not DG.usable(19, 19)


def test_minimum_area_and_threshold():
    H, W = 100, 100                       # 10,000 pixels: 0.005% -> 1 pixel, 0.02% -> 2, 0.1% -> 10
    p = torch.full((19, H, W), 1e-4)
    p[I["road"]] = 0.9
    p[I["road"], 0, 0:1] = 1e-4; p[I["bus"], 0, 0:1] = 0.9            # 1 sure pixel of bus
    p[I["road"], 1, 0:5] = 1e-4; p[I["car"], 1, 0:5] = 0.9            # 5 of car
    p[I["road"], 2, 0:10] = 1e-4; p[I["pole"], 2, 0:10] = 0.9         # 10 of pole
    p[I["road"], 3, 0:50] = 1e-4; p[I["sky"], 3, 0:50] = 0.4          # 50 of sky, not sure enough for 0.5
    lab = torch.zeros((H, W), dtype=torch.long)
    seen_names = []

    def second(idx):
        seen_names.append([NAMES19[i] for i in idx])
        return p[idx]
    r = DG.per_image(p, lab, SEEN, second, oracle=False)
    assert seen_names == [["road", "pole", "car"]], seen_names        # 0.02%: at least 2 pixels, value >= 0.5
    assert [NAMES19[c] for c in np.nonzero(r["desc"])[0]] == ["road", "pole", "car"]
    is_new = torch.ones(19, dtype=torch.bool); is_new[SEEN] = False
    c1, v1, _ = DG.decide(p, is_new)

    def names(tau, a_min):
        need = max(1, int(np.ceil(a_min * H * W - 1e-9)))
        cnt = torch.bincount(c1[v1 >= tau], minlength=19)
        return [NAMES19[c] for c in range(19) if cnt[c] >= need]
    assert set(names(0.5, 0.00005)) == {"road", "car", "pole", "bus"}
    assert set(names(0.5, 0.001)) == {"road", "pole"}
    assert set(names(0.3, 0.0002)) == {"road", "car", "pole", "sky"}
    # the stored columns of the grid differ from the main one exactly where those descriptions differ: with scores
    # that do not depend on the names, the bus pixel (fixed) stays bus in all of them
    for n in COLS[1:6]:
        assert r["cms"][K[n]][0, I["bus"]] == 1, n


def test_second_pass_shape_is_checked():
    p, lab = _hand()
    try:
        DG.per_image(p, lab, SEEN, lambda idx: p[idx][:-1], oracle=False)
    except ValueError as e:
        assert "second pass" in str(e)
    else:
        raise AssertionError("a second pass with a class missing was accepted")
    try:
        DG.per_image(p, lab[:, :-1], SEEN, _same(p))
    except ValueError:
        pass
    else:
        raise AssertionError("labels of another size were accepted")


def test_store_roundtrip_and_refusal():
    p, lab = _random(1)
    rec = DG.per_image(p, lab, SEEN, _same(p), oracle=True)
    with tempfile.TemporaryDirectory() as d:
        st = DG.Store(Path(d) / "R", 19, {"setup_sha": "x", "oracle": True})
        st.add("a/1", "a_000", rec); st.add("a/2", "a_000", rec)
        st.save()
        st2 = DG.Store(Path(d) / "R", 19, {"setup_sha": "x", "oracle": True})
        assert len(st2) == 2 and st2.has("a/1") and not st2.has("a/3") and RM.stored_n(Path(d) / "R") == 2
        arr = st2.arrays(["a/2", "a/1"])
        assert arr["cms"].shape == (2, len(COLS), 19, 19) and arr["desc"].shape == (2, 19)
        assert arr["stat"].shape == (2, len(DG.STAT)) and arr["cols"] == COLS and arr["ids"] == ["a/2", "a/1"]
        assert np.array_equal(arr["cms"][0], rec["cms"])
        try:
            st2.add("a/1", "a_000", rec)
        except ValueError:
            pass
        else:
            raise AssertionError("a duplicate image was accepted")
        try:
            DG.Store(Path(d) / "R", 19, {"setup_sha": "y", "oracle": True})
        except SystemExit as e:
            assert "altra impostazione" in str(e)
        else:
            raise AssertionError("a store written with another setup was accepted")


# --------------------------------------------------------------------------- readouts on built data
def _arr(n_img=24, n_groups=6, gain=0.0, seed=0, oracle=True, seen_loss=0.0):
    """Stored arrays where gradi turns a share `gain` of the rule's errors on the new classes into hits (negative:
    the opposite) and loses `seen_loss` of the seen classes' hits."""
    rng = np.random.default_rng(seed)
    C, Kc = 19, len(COLS)
    cms = np.zeros((n_img, Kc, C, C), np.int64)
    for i in range(n_img):
        base = np.zeros((C, C), np.int64)
        for c in range(C):
            n = int(rng.integers(400, 600))
            hit = int(n * (0.9 if c in SEEN else 0.5))
            base[c, c] = hit
            base[c, (c + 1) % C] = n - hit
        for k in range(Kc):
            cms[i, k] = base
        m = base.copy()
        for c in range(C):
            miss = m[c, (c + 1) % C]
            if c in NEW:
                mv = int(abs(gain) * (miss if gain > 0 else m[c, c]))
                m[c, c] += mv if gain > 0 else -mv
                m[c, (c + 1) % C] -= mv if gain > 0 else -mv
            elif seen_loss:
                mv = int(seen_loss * m[c, c])
                m[c, c] -= mv
                m[c, (c + 1) % C] += mv
        cms[i, K["gradi"]] = m
        if not oracle:
            cms[i, K["tetto"]] = 0
            cms[i, K["tetto_punteggi"]] = 0
    desc = np.zeros((n_img, C), np.int64)
    desc[:, :10] = 1
    stat = np.tile(np.array([1000, 800, 10, 1, 700, 650, 250, 100, 60, 10, 30, 1500], np.int64), (n_img, 1))
    return {"cms": cms, "desc": desc, "stat": stat, "cols": list(COLS), "ids": [f"c/{i}" for i in range(n_img)],
            "groups": [f"g{i % n_groups}" for i in range(n_img)], "meta": {"oracle": oracle}}


def _summ(gains, **kw):
    return {k: DG.summarize(_arr(gain=g, seed=j, oracle=k in DG.ORACLE_SETS, **kw), NAMES19, SEEN, n_boot=200)
            for j, (k, g) in enumerate(gains.items())}


def _adverse(gain):
    arrs = {k: _arr(gain=gain, seed=3 + j, oracle=False) for j, k in enumerate(DG.ADVERSE_SETS)}
    return DG.adverse_mean(arrs, NAMES19, n_boot=200)


def test_gate_summary_and_adverse_mean():
    ch = DG.choices_on_R(_arr(gain=0.2), NAMES19)
    assert ch["gate"]["pass"] and ch["gate"]["delta"] > 1 and abs(ch["miou_main_R"] - ch["miou_rule_R"] - ch["gate"]["delta"]) < 1e-9
    assert not DG.choices_on_R(_arr(gain=0.0), NAMES19)["gate"]["pass"]
    s = DG.summarize(_arr(gain=0.2), NAMES19, SEEN, n_boot=200)
    assert s["oracle"] and "tetto" in s["columns"] and s["vs_rule"]["gradi"]["delta"] > 1 and s["vs_rule"]["gradi"]["lo"] > 0
    assert abs(s["vs_rule"]["filtro"]["delta"]) < 1e-9 and 0 <= s["vs_rule_seen"]["delta"] < s["vs_rule"]["gradi"]["delta"]
    assert s["vs_rule_new"]["delta"] > s["vs_rule"]["gradi"]["delta"]
    d, a = s["description"], s["anchors"]
    assert d["names_mean"] == 10 and d["true_mean"] == 19 and d["precision"] == 100 and abs(d["recall"] - 1000 / 19) < 1e-6
    assert d["second_pass"] == 100 and abs(d["score_change"] - 0.0015) < 1e-9 and d["exact"] == 0
    assert d["per_class"]["road"] == {"present": 24, "described": 24, "both": 24}
    assert a["share_of_pixels"] == 80 and abs(a["right"] - 100 * 650 / 700) < 1e-9 and a["others_right_rule"] == 40
    assert a["others_right_main"] == 48 and abs(a["changed"] - 100 * 60 / 950) < 1e-9
    s2 = DG.summarize(_arr(gain=0.2, oracle=False), NAMES19, SEEN, n_boot=200)
    assert not s2["oracle"] and "tetto" not in s2["columns"] and "tetto" not in s2["vs_rule"] and "tetto" not in s2["per_class"]
    adv = _adverse(0.2)
    assert adv["gradi"]["lo"] > 0 and abs(adv["filtro"]["delta"]) < 1e-9 and "tetto" not in adv
    assert abs(adv["gradi-base"]["delta"] - adv["gradi"]["delta"]) < 1e-9 and abs(adv["resto-base"]["delta"]) < 1e-9
    assert DG.adverse_mean({DG.ADVERSE_SETS[0]: _arr()}, NAMES19, n_boot=50) == {}


def test_verdict_readings():
    ok, no = {"gate": {"delta": 0.4, "threshold": 0.25, "pass": True}}, {"gate": {"delta": 0.1, "threshold": 0.25, "pass": False}}
    full = lambda g_clean, g_shift, **kw: _summ({"R": g_clean, "V": g_clean, "val": g_clean, "val_shift": g_shift}, **kw)  # noqa: E731
    v = DG.verdict(full(0.2, 0.2), _adverse(0.2), ok, True)
    assert v["verdict"] == "AGGIUNGE" and v["fresh"] and v["clean_set"] == "val" and all(v["checks"].values()), v
    assert DG.verdict(full(0.2, 0.0), _adverse(0.2), ok, True)["verdict"] == "AGGIUNGE SOLO IN PULITO"
    assert DG.verdict(full(0.2, 0.2), _adverse(0.0), ok, True)["verdict"] == "AGGIUNGE SOLO IN PULITO"
    assert DG.verdict(full(0.004, 0.2), _adverse(0.2), ok, True)["verdict"] == "PICCOLA"
    assert DG.verdict(full(0.2, 0.2, seen_loss=0.05), _adverse(0.2), ok, True)["verdict"] == "PICCOLA"
    assert DG.verdict(full(-0.05, 0.2), _adverse(0.2), ok, True)["verdict"] == "PEGGIORA"
    assert DG.verdict(full(0.0, 0.2), _adverse(0.2), ok, True)["verdict"] == "NON AGGIUNGE"
    assert DG.verdict(full(0.2, 0.2), _adverse(0.2), no, True)["verdict"].startswith("INCOERENTE")
    dev = _summ({"R": 0.2, "V": 0.2})
    v = DG.verdict(dev, _adverse(0.2), ok, False)
    assert v["verdict"] == "SOLO SVILUPPO: AGGIUNGE (senza Cityscapes val)" and v["clean_set"] == "V" and not v["fresh"]
    assert DG.verdict(dev, {}, ok, False)["verdict"] == "SOLO SVILUPPO: AGGIUNGE SOLO IN PULITO (senza Cityscapes val)"
    assert DG.verdict(_summ({"R": 0.0, "V": -0.05}), _adverse(0.0), no, False)["verdict"] == "FERMA SU R (sviluppo: PEGGIORA)"
    assert DG.verdict(_summ({"R": 0.2}), {}, ok, False)["verdict"] == "INCOMPLETA"
    assert DG.verdict(_summ({"R": 0.0}), {}, no, False)["verdict"].startswith("FERMA SU R")


def test_report_block_fits():
    summ = _summ({"R": 0.2, "V": 0.2, "val": 0.2, "val_shift": 0.1})
    for j, k in enumerate(DG.ADVERSE_SETS):
        summ[k] = DG.summarize(_arr(gain=0.1, seed=3 + j, oracle=False), NAMES19, SEEN, n_boot=200)
    adv = _adverse(0.1)
    ch = DG.choices_on_R(_arr(gain=0.2), NAMES19)
    meta = {"commit": "abc", "O_sha": "f" * 64, "rule_sha": "r", "warnings": [], "opening": {"opened_at": "oggi"},
            "cross_check": [{"set": "R pulito (sviluppo)", "images": 4, "frac_base": 0.0, "frac_rule": 0.0}],
            "self_check": {"inject": True, "d_full": 0.0, "d_sub": 0.0}}
    ver = DG.verdict(summ, adv, ch, True)
    blk = DG.short_md(summ, adv, ver, NAMES19, SEEN, meta).strip().splitlines()
    assert blk[0] == f"Filtro per gradi · verdetto: {ver['verdict']}" and len(blk) <= 34, len(blk)
    assert sum("Δ" in x and x.startswith("  ") for x in blk) >= 9 and any("val pulita" in x for x in blk)
    assert any("seconda apertura" in x for x in blk) and any("Controllo con la run della regola" in x for x in blk)
    full = DG.report_md(summ, adv, ver, ch, NAMES19, SEEN, meta)
    assert DG.RULE_TEXT in full and "tetto" in full and "Descrizione per classe" in full
    dev = {k: v for k, v in summ.items() if k not in DG.STAGE_B}
    ver = DG.verdict(dev, adv, ch, False)
    blk = DG.short_md(dev, adv, ver, NAMES19, SEEN, {**meta, "opening": None, "fresh_note": "Cityscapes val non riaperta"})
    assert "V pulito" in blk and "val pulita" not in blk and "Cityscapes val non riaperta" in blk
    assert json.loads(json.dumps(DG.rule_record()))["text"] == DG.RULE_TEXT
    assert "0,02%" in DG.RULE_TEXT and DG.A_MIN == 0.0002 and DG.TAU == 0.5


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"{len(fns)} checks passed (mmhg/degrees.py)")
