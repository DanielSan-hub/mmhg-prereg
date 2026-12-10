#!/usr/bin/env python
"""CPU checks of the visibility check «sapere quando non si vede» (synthetic data, fake S²-Corr; nothing here is a
result).

  1. measures: UIoU at every threshold, «senza segnalazioni», oracle and AUROC from the per-image histograms equal a
     direct per-pixel computation of the definitions;
  2. image operations: box mean/std and minimum filter equal brute force; the three edits do what they say;
  3. data: zips laid out like the ACDC downloads (with decoys) are found; groups never straddle the halves; the two
     data checks of the rule (masks present, unreadable share) give SOSPESO when they should;
  4. the name bank of cue 8: no vocabulary name or synonym, no duplicates;
  5. selection, bootstrap and decision on planted signals: VIVA, MORTA, GRIGIA, AUROC-only mode;
  6. the model path on tests/fake_s2corr.FakeSW: the code check passes (and fails on broken window steps), the whole
     dati -> misura -> analisi flow runs, resumes, refuses a rule changed after registration, falls back to ViT-B.
"""
from __future__ import annotations

import copy
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from mmhg import visibility as V  # noqa: E402

H, W = 48, 96


def _png(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(a).save(b, format="PNG")
    return b.getvalue()


# ------------------------------------------------------------------ 1. measures
def brute_uiou(h, pr, j, flag, classes=range(V.C19)):
    ious = []
    for c in classes:
        gt_c = h == c
        if gt_c.sum() == 0:
            continue
        tp = ((gt_c & (pr == c) & ~flag) | (gt_c & j & flag)).sum()
        fp = ((~gt_c) & (pr == c) & ~flag).sum()
        fn = (gt_c & ~j & flag).sum() + (gt_c & (pr != c) & ~flag).sum()
        ious.append(tp / max(tp + fp + fn, 1))
    return 100.0 * float(np.mean(ious))


def brute_auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5 * eq) / (len(pos) * len(neg)))


def test_measures():
    import torch

    rng = np.random.default_rng(0)
    n = 3000
    h = rng.choice([0, 2, 5, 11, 13, 255], size=n, p=[.3, .2, .1, .15, .2, .05]).astype(np.int64)
    j = rng.random(n) < 0.25
    pr = np.where(rng.random(n) < np.where(j, 0.4, 0.8), h, rng.choice([0, 2, 5, 11, 13, 7], size=n))
    pr[h == 255] = rng.choice([0, 2], size=(h == 255).sum())
    K = 3
    s = np.stack([rng.random(n) + 0.6 * j, rng.random(n), np.round(rng.random(n) * 3) / 3]).astype(np.float32)
    nb = 16
    edges = [list(np.unique(np.quantile(s[k], np.arange(1, nb) / nb).astype(np.float32)).astype(float)) for k in range(K)]
    edges[2] = list(V.DISCRETE_EDGES[5])
    t = lambda a: torch.from_numpy(np.asarray(a))[None]          # noqa: E731
    H1, H2 = V.image_histograms(torch.from_numpy(s)[:, None, :], edges, t(h.astype(np.uint8)), t(pr), t(j), nb)
    assert H1.shape == (K, 19, 2, 2, nb) and H2.shape == (K, 19, 2, nb)
    assert all(int(H1[k].sum()) == int((h != 255).sum()) for k in range(K))
    cv = V.curves(H1, H2)
    valid = h != 255
    hv, pv, jv = h[valid], pr[valid], j[valid]
    for k in range(K):
        b = np.searchsorted(np.asarray(edges[k], np.float32), s[k][valid], side="right")
        for tt in range(nb + 1):
            ref = brute_uiou(hv, pv, jv, b >= tt)
            assert abs(cv[k, tt] - ref) < 1e-9, (k, tt, cv[k, tt], ref)
        au = V.aurocs(H1)[k]
        ref = brute_auroc(b[jv], b[~jv])
        assert abs(au - ref) < 1e-12, (k, au, ref)
    none, orc = V.none_and_oracle(H1, H2)
    assert abs(none - brute_uiou(hv, pv, jv, np.zeros_like(jv))) < 1e-9
    assert abs(orc - brute_uiou(hv, pv, jv, jv.copy())) < 1e-9
    assert abs(cv[0, nb] - none) < 1e-9 and orc > none
    # seen/unseen restriction
    seen = list(V.SEEN)
    m = np.isin(hv, seen)
    b0 = np.searchsorted(np.asarray(edges[0], np.float32), s[0][valid], side="right")
    assert abs(V.aurocs(H1[:1], seen)[0] - brute_auroc(b0[m & jv], b0[m & ~jv])) < 1e-12
    print(f"1. misure: ok (UIoU a ogni soglia, oracolo {orc:.1f}, senza segnalazioni {none:.1f}, AUROC uguali al calcolo diretto)")


# ------------------------------------------------------------------ 2. image operations
def test_image_ops():
    import torch

    rng = np.random.default_rng(1)
    x = torch.from_numpy(rng.random((9, 11)))
    for k in (3, 5, 31):
        bm = V.box_mean(x, k).numpy()
        mf = V.min_filter(x, k).numpy()
        r = k // 2
        for yy in range(9):
            for xx in range(11):
                win = x.numpy()[max(0, yy - r):yy + r + 1, max(0, xx - r):xx + r + 1]
                assert abs(bm[yy, xx] - win.mean()) < 1e-12 and mf[yy, xx] == win.min()
    img = (rng.random((40, 60, 3)) * 255).astype(np.uint8)
    pc = V.physical_cues(torch.from_numpy(img))
    assert pc.shape == (3, 40, 60) and float(pc.min()) >= -1e-6 and float(pc.max()) <= 1 + 1e-6
    dark = (img * 0.2).astype(np.uint8)
    pd = V.physical_cues(torch.from_numpy(dark))
    assert float(pd[0].mean()) > float(pc[0].mean())            # darker image: higher «luminosità bassa»
    cfg = yaml.safe_load(open(ROOT / "configs" / "visibilita.yaml"))["indizi"]
    e = V.edits(dark, cfg)
    assert [a.shape for a in e] == [dark.shape] * 3 and all(a.dtype == np.uint8 for a in e)
    assert e[0].mean() > dark.mean() and e[1].std() > dark.std()
    # synthetic haze I = J t + A (1 - t): dehazing raises the contrast
    J = (rng.random((40, 60, 3)) ** 2 * 255)
    hazy = np.clip(J * 0.4 + 230 * 0.6, 0, 255).astype(np.uint8)
    deh = e2 = V.edit_dehaze(hazy, 15, 0.95, 0.1, 0.001)
    assert deh.std() > 1.5 * hazy.std(), (deh.std(), hazy.std())
    assert float(V.physical_cues(torch.from_numpy(hazy))[2].mean()) > float(V.physical_cues(torch.from_numpy(e2))[2].mean())
    print("2. operazioni sulle immagini: ok (filtri uguali al calcolo diretto, ritocchi coerenti)")


# ------------------------------------------------------------------ 3. data
def scene(rng, dark_inv=True):
    lab = np.full((H, W), 2, np.uint8)
    lab[: H // 4] = 10
    lab[3 * H // 4:] = 0
    for _ in range(3):
        c = int(rng.choice([5, 8, 11, 12, 13, 18, 9]))
        y, x = int(rng.integers(H // 4, 3 * H // 4 - 8)), int(rng.integers(0, W - 12))
        lab[y:y + 8, x:x + 12] = c
    lab[0, :3] = 255
    pal = np.random.default_rng(7).integers(40, 255, (256, 3)).astype(np.uint8)
    img = (pal[lab] * 0.8 + rng.integers(0, 50, (H, W, 3))).astype(np.uint8)
    inv = np.zeros((H, W), bool)
    y0, x0 = int(rng.integers(0, H // 2)), int(rng.integers(0, W // 2))
    inv[y0:y0 + H // 3, x0:x0 + W // 3] = True
    if dark_inv:
        img[inv] = (img[inv] * 0.12).astype(np.uint8)          # the unreadable part is (almost) black
    return img, lab, inv


def make_acdc(folder: Path, n_val=None, n_train=4, rng=None, inv_mode="ok", drop_mask=None):
    n_val = n_val or {"fog": 6, "night": 8, "rain": 6, "snow": 6}
    rng = rng or np.random.default_rng(3)
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / "rgb_anon_trainvaltest.zip", "w") as zi, \
            zipfile.ZipFile(folder / "gt_trainval.zip", "w") as zg:
        for cond in V.CONDITIONS:
            for split, n in (("train", n_train), ("val", n_val[cond]), ("test", 1)):
                for k in range(n):
                    seq = f"GOPR04{k % 2}{V.CONDITIONS.index(cond)}"
                    stem = f"{seq}_frame_{k:06d}"
                    img, lab, inv = scene(rng)
                    zi.writestr(f"rgb_anon/{cond}/{split}/{seq}/{stem}_rgb_anon.png", _png(img))
                    zi.writestr(f"rgb_anon/{cond}/{split}_ref/{seq}/{stem}_rgb_ref_anon.png", _png(img))
                    if split == "test":
                        continue
                    zg.writestr(f"gt/{cond}/{split}/{seq}/{stem}_gt_labelTrainIds.png", _png(lab))
                    zg.writestr(f"gt/{cond}/{split}/{seq}/{stem}_gt_labelIds.png", _png(lab + 1))
                    zg.writestr(f"gt/{cond}/{split}/{seq}/{stem}_gt_labelColor.png", _png(np.stack([lab] * 3, -1)))
                    m = inv if inv_mode == "ok" else ~inv
                    if drop_mask is None or not (split == "val" and k == drop_mask and cond == "fog"):
                        zg.writestr(f"gt/{cond}/{split}/{seq}/{stem}_gt_invIds.png", _png(m.astype(np.uint8)))
                    zg.writestr(f"gt/{cond}/{split}/{seq}/{stem}_gt_invColor.png", _png(np.stack([m.astype(np.uint8) * 255] * 3, -1)))
    return n_val


def test_data(tmp: Path):
    nv = make_acdc(tmp / "zips")
    found, notes = V.scan(str(tmp / "zips"))
    assert len(found["val"]["image"]) == sum(nv.values()) and len(found["val"]["inv"]) == sum(nv.values())
    assert len(found["train"]["image"]) == 16 and len(found["train"]["label"]) == 16
    assert all(v[1]["suffix"] == "invIds" for v in found["val"]["inv"].values())
    assert set(found["_gt_suffixes_val"]) >= {"labelTrainIds", "invIds", "invColor"}
    dcfg = {"blocco": 2, "seme_meta": 0}
    man = V.build_manifest(found, dcfg)
    assert V.build_manifest(found, dcfg)["hash"] == man["hash"]
    side = {}
    for it in man["val"]:
        assert side.setdefault(it["group"], it["half"]) == it["half"], "group split across halves"
    for c in V.CONDITIONS:
        hv = [it["half"] for it in man["val"] if it["condition"] == c]
        assert abs(hv.count("A") - hv.count("B")) <= 2, (c, hv)
    ok = V.check_data(man, nv, 16, 0.01, 0.5, log=lambda *_: None)
    assert ok["ok"] and 0.05 < ok["invalid_fraction"] < 0.2, ok
    # SOSPESO: a mask missing, or masks inverted
    make_acdc(tmp / "zips_drop", drop_mask=1)
    f2, _ = V.scan(str(tmp / "zips_drop"))
    d2 = V.check_data(V.build_manifest(f2, dcfg), nv, 16, 0.01, 0.5, log=lambda *_: None)
    assert not d2["ok"] and d2["sospeso"] and "senza maschera" in d2["reason"], d2
    make_acdc(tmp / "zips_inv", inv_mode="inverted")
    f3, _ = V.scan(str(tmp / "zips_inv"))
    d3 = V.check_data(V.build_manifest(f3, dcfg), nv, 16, 0.01, 0.5, log=lambda *_: None)
    assert not d3["ok"] and d3["sospeso"] and "rovesciata" in d3["reason"], d3
    # incomplete counts are not SOSPESO (data still to download)
    d4 = V.check_data(man, dict(nv, fog=100), 16, 0.01, 0.5, log=lambda *_: None)
    assert not d4["ok"] and not d4["sospeso"]
    cal = V.calibration_items(man["train"], 2)
    assert len(cal) == 8 and all(it["id"].split("/")[0] in V.CONDITIONS for it in cal)
    print(f"3. dati: ok ({sum(nv.values())} val, 16 train, metà a gruppi, SOSPESO con maschera mancante o rovesciata)")
    return man


# ------------------------------------------------------------------ 4. bank
def test_bank():
    names, info = V.bank_names(str(ROOT / "configs" / "visibilita_banca.json"))
    keys = [V._key(n) for n in names]
    assert len(keys) == len(set(keys)), "duplicates in the bank"
    excluded = {V._key(s) for syn in V.VOCAB_SYNONYMS.values() for s in syn}
    assert not (set(keys) & excluded)
    for must in ("tree", "deer", "traffic cone", "dog", "grass"):
        assert must in keys, must
    assert 1800 < info["n"] < 2500, info
    assert all("{" not in n and "}" not in n for n in names)
    print(f"4. banco dei nomi: ok ({info['n']} nomi: {info['per_fonte']}; tolti {info['esclusi_vocabolario']} del vocabolario, "
          f"{info['doppioni']} doppioni)")


# ------------------------------------------------------------------ 5. selection, bootstrap, decision
RULE = {"inv_min": 0.01, "inv_max": 0.5, "viva_G": 0.5, "viva_G_lo": 0.25, "viva_auroc": 0.75, "viva_diff": 0.05,
        "morta_G": 0.25, "morta_auroc": 0.65, "margine_min": 1.0}


def planted(strength, n_img=48, n_pix=1500, wrong_on_invalid=0.7, seed=0, informative=2):
    """Per-image histograms where cue `informative` separates invalid pixels with the given strength."""
    import torch

    rng = np.random.default_rng(seed)
    items, per = [], []
    nb = 32
    edges = [list(np.linspace(0.05, 0.95, nb - 1)) for _ in range(V.K_CUES)]
    edges[5] = list(V.DISCRETE_EDGES[5])
    for i in range(n_img):
        cond = V.CONDITIONS[i % 4]
        h = rng.choice([0, 2, 8, 10, 13, 11], size=n_pix)
        j = rng.random(n_pix) < 0.2
        wrong = rng.random(n_pix) < np.where(j, wrong_on_invalid, 0.1)
        pr = np.where(wrong, (h + 1) % 19, h)
        s = rng.random((V.K_CUES, n_pix)) * (1 - strength)
        s[informative] += strength * j
        s[0] = rng.random(n_pix) * 0.9 + 0.1 * j                  # confidence: weak
        s[5] = np.round(rng.random(n_pix) * 3) / 3
        H1, H2 = V.image_histograms(torch.from_numpy(s.astype(np.float32))[:, None, :], edges,
                                    torch.from_numpy(h.astype(np.uint8))[None], torch.from_numpy(pr)[None],
                                    torch.from_numpy(j)[None], nb)
        per.append((H1.astype(np.float64), H2.astype(np.float64)))
        items.append({"id": f"{cond}/s/{i}", "condition": cond, "group": f"{cond}/g{i // 3}", "half": "A" if (i // 12) % 2 == 0 else "B"})
    return per, items


def run_planted(strength, **kw):
    per, items = planted(strength, **kw)
    keys, H1g, H2g, half, cond = V.group_sums(per, items)
    R = V.analyse(H1g, H2g, half, cond, RULE, 60, 0, log=lambda *_: None)
    return R, V.decide(R, RULE, {"ok": True})


def test_decisions():
    R, d = run_planted(0.9)
    assert R["main"]["choices"] == [2, 2] and R["chosen"] == 2 and d[0] == "VIVA", (R["main"], d)
    assert R["main"]["G"] > 0.6 and R["ci"]["G"][0] > 0.25 and R["main"]["diff"] > 0.1
    R0, d0 = run_planted(0.0)
    assert d0[0] == "MORTA", (R0["main"], d0)
    Rg, dg = run_planted(0.2, informative=6)
    assert dg[0] in ("GRIGIA", "MORTA"), dg
    # oracle margin ~0 (predictions on invalid pixels as good as elsewhere): AUROC-only mode
    Ra, da = run_planted(0.9, wrong_on_invalid=0.0)
    assert Ra["mode"] == "auroc" and da[0] == "VIVA", (Ra["margin_all"], da)
    # SOSPESO overrides everything
    assert V.decide(R, RULE, {"ok": False, "reason": "x"})[0] == "SOSPESO"
    # decision paths on hand-made summaries
    base = copy.deepcopy(R)
    base["main"].update(G=0.6, auroc=0.8, diff=0.06)
    base["ci"].update(G=[0.3, 0.9], diff=[0.01, 0.1])
    assert V.decide(base, RULE, {"ok": True})[0] == "VIVA"
    b2 = copy.deepcopy(base); b2["ci"]["diff"] = [-0.01, 0.1]
    assert V.decide(b2, RULE, {"ok": True})[0] == "GRIGIA"
    b3 = copy.deepcopy(base); b3["main"]["G"] = 0.2
    assert V.decide(b3, RULE, {"ok": True})[0] == "MORTA"
    b4 = copy.deepcopy(base); b4["main"]["auroc"] = 0.6
    assert V.decide(b4, RULE, {"ok": True})[0] == "MORTA"
    b5 = copy.deepcopy(base); b5["ci"]["G"] = [0.2, 0.9]
    assert V.decide(b5, RULE, {"ok": True})[0] == "GRIGIA"
    print(f"5. scelta e regola: ok (segnale forte VIVA G {R['main']['G']:+.2f} [{R['ci']['G'][0]:.2f}, {R['ci']['G'][1]:.2f}], "
          f"nessun segnale {d0[0]}, debole {dg[0]}, margine nullo -> solo AUROC {da[0]})")


# ------------------------------------------------------------------ 6. model path on the fake S²-Corr
def fake_model(seed=0):
    import torch
    from fake_s2corr import FakeSW

    torch.manual_seed(seed)
    m = FakeSW(V.CS19_NAMES[:7], V.CS19_NAMES).eval()
    return m


def fake_builders(VM):
    VM.build_vitl = lambda cfg: (fake_model(0), {"name": "vitl", "tag": "vitl:finto", "min_size_test": 48, "max_size_test": 96})
    VM.build_vitb = lambda cfg, root: (fake_model(1), {"name": "vitb", "tag": "vitb:finto", "min_size_test": 48, "max_size_test": 96})


def test_runner(tmp: Path, man):
    import torch
    from mmhg import visibility_model as VM

    cfg = yaml.safe_load(open(ROOT / "configs" / "visibilita.yaml"))
    r = VM.Runner(fake_model(), {"name": "vitl", "tag": "x", "min_size_test": 48, "max_size_test": 96}, torch.device("cpu"))
    bank = ["tree", "dog", "deer", "traffic cone", "bench"]
    info = r.prepare_text(V.PHRASES, bank)
    assert info == {"n_classi": 19, "n_frasi": 6, "n_banca": 5, "dim": 48}, info
    items = V.calibration_items(man["train"], 1)[:2]
    ds = VM.Images(items, 48, 96, True, True, False, cfg["indizi"])
    samples = [ds[0], ds[1]]
    chk = VM.code_check(r, samples, cfg["indizi"], 32)
    assert chk["ok"], chk
    assert chk["rows"][0]["grid"] == [3, 8, 8] and chk["rows"][0]["windows"] == 3
    # cues 7 and 8 equal a direct computation at token level, carried by the official steps
    p, dense, _ = r.forward(samples[0]["x"], H, W, tap=True)
    f = torch.nn.functional.normalize(dense.float(), dim=-1)
    s7 = (f @ r.Eph.t()).max(-1).values - (f @ r.E19.t()).max(-1).values
    s8 = -(f @ r.Ebank.t()).max(-1).values
    maps = torch.stack([s7, s8], 1).reshape(3, 2, 8, 8)
    tc = r.text_cues(dense, H, W)
    assert torch.allclose(tc, r.tail(maps, H, W), atol=1e-6)
    # a broken window step must fail the check
    good = r.windows
    r.windows = lambda: (lambda c, K, hw: ([(y, max(0, x - 3)) for y, x in c], K, hw))(*good())
    bad = VM.code_check(r, samples[:1], cfg["indizi"], 32)
    assert not bad["ok"] and bad["worst"]["tail"] > 1e-3, bad["worst"]
    r.windows = good
    # wrong text side must fail too
    real = r.raw_text
    r.raw_text = lambda names, key="__visibilita__": real(names, key) * 1.01
    assert not VM.code_check(r, samples[:1], cfg["indizi"], 32)["ok"]
    r.raw_text = real
    print(f"6a. modello finto: ok (controllo del codice {chk['worst']}, indizi 7 e 8 uguali al calcolo diretto, "
          "finestre sbagliate e testo sbagliato bocciati)")


def write_cfg(tmp: Path, nv, tol=100.0, scelta="auto") -> Path:
    cfg = yaml.safe_load(open(ROOT / "configs" / "visibilita.yaml"))
    cfg["paths"].update(zips=str(tmp / "zips"), out=str(tmp / "run"), s2corr_repo=str(tmp / "s2"))
    cfg["model"]["device"] = "cpu"
    cfg["model"]["scelta"] = scelta
    (tmp / "w").mkdir(exist_ok=True)
    for k in ("eva_weights", "checkpoint"):
        p = tmp / "w" / k
        p.write_bytes(b"x")
        cfg["model"]["vitl"][k] = str(p)
    cfg["dati"].update(attese=nv, attese_train=16, blocco=2)
    cfg["calibrazione"].update(immagini_per_condizione=2, pixel_per_immagine=500, bin=48)
    cfg["analisi"]["bootstrap"] = 40
    cfg["riproduzione"]["tolleranza"] = tol
    cfg["misura"]["workers"] = 0
    p = tmp / f"vis_{tol:g}_{scelta}.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    return p


def run_flow(tmp: Path):
    import importlib.util

    from mmhg import visibility_model as VM
    from mmhg.config import load_yaml

    spec = importlib.util.spec_from_file_location("visibilita_script", ROOT / "scripts" / "visibilita.py")
    S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    fake_builders(VM)
    S.ensure_vitl_weights = lambda cfg, z: {"eva": True, "checkpoint": True}
    nv = {"fog": 6, "night": 8, "rain": 6, "snow": 6}
    cfg = load_yaml(str(write_cfg(tmp, nv)))
    assert S.cmd_dati(cfg) == 0
    assert S.cmd_misura(cfg) == 0
    out = Path(cfg["paths"]["out"])
    rep = (out / "analisi" / "report.md").read_text()
    assert "DECISIONE:" in rep and "Modello: S²-Corr ViT-L" in rep and "riprodotto" in rep, rep
    R = json.loads((out / "analisi" / "risultati.json").read_text())
    lum = next(row for row in R["table"] if row["name"] == "luminosita")
    assert lum["auroc"] > 0.9, R["table"]                      # planted: the unreadable part is dark
    assert len(list((out / "misure").glob("*.npz"))) == sum(nv.values())
    m0 = {f.name: f.stat().st_mtime for f in (out / "misure").glob("*.npz")}
    assert S.cmd_misura(cfg) == 0                               # rerun: everything resumed
    assert {f.name: f.stat().st_mtime for f in (out / "misure").glob("*.npz")} == m0
    assert (out / "analisi" / "report.md").read_text() == rep
    cfg2 = load_yaml(str(write_cfg(tmp, nv))); cfg2["regola"]["viva_G"] = 0.4
    try:
        S.cmd_analisi(cfg2)
        raise AssertionError("analisi must refuse a rule changed after registration")
    except SystemExit as e:
        assert "cambiato dopo la registrazione" in str(e)
    # reproduction out of tolerance: the ViT-B takes over (new output folder)
    cfg3 = load_yaml(str(write_cfg(tmp, nv, tol=0.0)))
    cfg3["paths"]["out"] = str(tmp / "run_b")
    assert S.cmd_dati(cfg3) == 0 and S.cmd_misura(cfg3) == 0
    rep3 = (Path(cfg3["paths"]["out"]) / "analisi" / "report.md").read_text()
    assert "il nostro ViT-B" in rep3 and "fuori tolleranza" in rep3, rep3
    # SOSPESO: inverted masks stop before any model output
    make_acdc(tmp / "zips_bad", inv_mode="inverted")
    cfg4 = load_yaml(str(write_cfg(tmp, nv)))
    cfg4["paths"].update(zips=str(tmp / "zips_bad"), out=str(tmp / "run_bad"))
    assert S.cmd_dati(cfg4) == 2
    assert not (Path(cfg4["paths"]["out"]) / "registrazione.json").exists()
    rep4 = (Path(cfg4["paths"]["out"]) / "analisi" / "report.md").read_text()
    assert "DECISIONE: SOSPESO" in rep4
    print("6b. flusso dati -> misura -> analisi sul modello finto: ok (ripresa, regola bloccata, ViT-B di riserva, SOSPESO); "
          "report del modello finto (numeri senza significato):")
    print("   " + rep.replace("\n", "\n   "))


def main():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_measures()
        test_image_ops()
        man = test_data(tmp / "dati")
        test_bank()
        test_decisions()
        make_acdc(tmp / "flow" / "zips")
        test_runner(tmp / "flow", man)
        run_flow(tmp / "flow")
    print("Tutte le prove del controllo visibilità passate.")


if __name__ == "__main__":
    main()
