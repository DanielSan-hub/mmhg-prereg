#!/usr/bin/env python
"""CPU checks of the per-domain correction study (synthetic data, fake S²-Corr; nothing here is a result).

  1. data: zips laid out like the real downloads (with decoys: val/test splits, colour maps, v2.0 labels) are found,
     extracted and converted (Mapillary v1.2 ids -> trainIds); groups never straddle the halves; the manifest is
     deterministic and a later domain does not change the frozen ones;
  2. offsets: the one-pass curve of a class equals a direct recomputation for every grid value; the fit never
     loses; the fitted offsets recover a known bias;
  3. measurement on tests/fake_s2corr.FakeSW: the code check passes (corrector == untouched official call, memo,
     weight restore, alpha has an effect), chunks are written and resumed, the arrays are consistent;
  4. the whole `misura` + `analisi` flow of scripts/domini.py on the fake model, the report and every decision path;
  7. the per-class text add-on: the entropy choice on known statistics, and its analysis and decision on known effects.
"""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))

from mmhg import domini_data as DD  # noqa: E402
from mmhg import domini_fit as F  # noqa: E402

RNG = np.random.default_rng(0)
H, W = 48, 96


def _png(arr: np.ndarray, mode=None) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(b, format="PNG")
    return b.getvalue()


def _jpg(arr: np.ndarray) -> bytes:
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG", quality=95)
    return b.getvalue()


def _scene(rng, h=H, w=W):
    """Image and 19-class label with large regions (road bottom, sky top, a few objects)."""
    lab = np.full((h, w), 2, np.uint8)               # building
    lab[: h // 4] = 10                                # sky
    lab[3 * h // 4:] = 0                              # road
    for _ in range(3):
        c = int(rng.choice([5, 8, 11, 12, 13, 18, 9]))
        y, x = int(rng.integers(h // 4, 3 * h // 4 - 8)), int(rng.integers(0, w - 12))
        lab[y:y + 8, x:x + 12] = c
    lab[0, :3] = 255
    pal = rng.integers(0, 255, (256, 3)).astype(np.uint8)
    img = pal[lab] // 2 + rng.integers(0, 60, (h, w, 3)).astype(np.uint8)
    return img.astype(np.uint8), lab


INV_MAP = {}
for k, v in DD.MAPILLARY_TO_TRAIN_ID.items():
    INV_MAP.setdefault(v, k)


def make_zips(folder: Path, n_acdc_per_cond=6, n_bdd=10, n_map=12, rng=RNG):
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / "rgb_anon_trainvaltest.zip", "w") as zi, \
            zipfile.ZipFile(folder / "gt_trainval.zip", "w") as zg:
        for cond in DD.CONDITIONS:
            for split, n in (("train", n_acdc_per_cond), ("val", 2), ("test", 1)):
                for j in range(n):
                    seq = f"GOPR04{j % 2}{DD.CONDITIONS.index(cond)}"
                    stem = f"{seq}_frame_{j:06d}"
                    img, lab = _scene(rng)
                    zi.writestr(f"rgb_anon/{cond}/{split}/{seq}/{stem}_rgb_anon.png", _png(img))
                    zi.writestr(f"rgb_anon/{cond}/{split}_ref/{seq}/{stem}_rgb_ref_anon.png", _png(img))
                    if split != "test":
                        zg.writestr(f"gt/{cond}/{split}/{seq}/{stem}_gt_labelTrainIds.png", _png(lab))
                        zg.writestr(f"gt/{cond}/{split}/{seq}/{stem}_gt_labelIds.png", _png(lab + 1))
                        zg.writestr(f"gt/{cond}/{split}/{seq}/{stem}_gt_labelColor.png", _png(np.stack([lab] * 3, -1)))
    with zipfile.ZipFile(folder / "bdd100k_images_10k.zip", "w") as zi, \
            zipfile.ZipFile(folder / "bdd100k_sem_seg_labels_trainval.zip", "w") as zl:
        for split, n in (("val", n_bdd), ("train", 3)):
            for j in range(n):
                stem = f"{j // 2:08x}-{j:08x}"
                img, lab = _scene(rng)
                zi.writestr(f"bdd100k/images/10k/{split}/{stem}.jpg", _jpg(img))
                zl.writestr(f"bdd100k/labels/sem_seg/masks/{split}/{stem}.png", _png(lab))
                zl.writestr(f"bdd100k/labels/sem_seg/colormaps/{split}/{stem}.png", _png(np.stack([lab] * 3, -1)))
    truth = {}
    with zipfile.ZipFile(folder / "An-Mapillary-Vistas-v2.zip", "w") as zm:
        for split, n in (("validation", n_map), ("training", 3)):
            for j in range(n):
                stem = f"m{j:04d}{split[0]}"
                img, lab = _scene(rng)
                mid = np.vectorize(lambda t: INV_MAP.get(int(t), 65))(lab).astype(np.uint8)
                mid[lab == 255] = 63                     # an id that maps to "ignore"
                zm.writestr(f"{split}/images/{stem}.jpg", _jpg(img))
                zm.writestr(f"{split}/v1.2/labels/{stem}.png", _png(mid))
                zm.writestr(f"{split}/v2.0/labels/{stem}.png", _png((mid + 7) % 120))
                if split == "validation":
                    truth[stem] = lab
    return truth


# ------------------------------------------------------------------ 1. data
def test_data(tmp: Path):
    truth = make_zips(tmp / "zips")
    found, notes = DD.scan(str(tmp / "zips"))
    n = {d: (len(found[d]["image"]), len(found[d]["label"])) for d in DD.DOMAINS}
    assert n == {"acdc": (24, 24), "bdd": (10, 10), "mapillary": (12, 12)}, n
    items = DD.extract(found, str(tmp / "data"), log=lambda *_: None)
    for d in DD.DOMAINS:
        chk = DD.check_items(items[d], str(tmp / "data"))
        assert chk["n_size_mismatch"] == 0 and chk["n_bad_label_values"] == 0, (d, chk)
    for it in items["mapillary"]:
        lab = np.asarray(Image.open(tmp / "data" / it["label"]))
        assert np.array_equal(lab, truth[it["stem"]]), it["stem"]
    m1 = DD.build_manifest(items, [0, 1, 2], acdc_block=2)
    m2 = DD.build_manifest(items, [0, 1, 2], acdc_block=2)
    assert m1["hash"] == m2["hash"]
    for d in DD.DOMAINS:
        its = m1["domains"][d]["items"]
        for s in ("0", "1", "2"):
            side = {}
            for it in its:
                assert side.setdefault(it["group"], it["halves"][s]) == it["halves"][s], "group split across halves"
            hv = [it["halves"][s] for it in its]
            assert abs(hv.count("A") - hv.count("B")) <= 2 + (2 if d == "acdc" else 0), (d, s, hv)
        if d == "acdc":
            for cond in DD.CONDITIONS:
                hv = [it["halves"]["0"] for it in its if it["condition"] == cond]
                assert "A" in hv and "B" in hv
    # a domain added later does not touch the frozen ones
    partial = DD.build_manifest({"acdc": items["acdc"], "bdd": [], "mapillary": []}, [0, 1, 2], 2)
    merged = DD.merge_manifest(partial, m1)
    assert DD.domain_hash(merged, "acdc") == DD.domain_hash(partial, "acdc")
    assert merged["domains"]["bdd"]["n"] == 10
    print("1. dati: ok (zip trovati, esche ignorate, Mapillary convertito, metà per gruppi, manifest stabile)")


# ------------------------------------------------------------------ 2. offsets
def test_offsets():
    rng = np.random.default_rng(1)
    C, n = 5, 3000
    y = rng.integers(0, C, n)
    S = rng.normal(0, 1, (n, C))
    S[np.arange(n), y] += 1.5
    S[:, 3] -= 2.0                      # class 3 under-scored: an offset of about +2 should help
    w = rng.uniform(0.5, 3.0, n)
    S64 = F.prepare_scores(S.astype(np.float16))
    grid = F.offset_grid([-4, 4, 0.25])
    b = rng.normal(0, 0.3, C)
    gt = np.bincount(y, weights=w, minlength=C)
    for c in range(C):
        curve = F._class_curve(S64, y, w, b, c, grid, gt)
        for j in (0, 7, 16, 23, len(grid) - 1):
            bb = b.copy(); bb[c] = grid[j]
            direct = F.miou(F.weighted_conf(y, F.predict(S64, bb), w, C))
            assert abs(direct - curve[j]) < 1e-9, (c, j, direct, curve[j])
    bf, trace = F.fit_offsets([(S64, y, w)], grid, sweeps=6)
    assert all(t2 >= t1 - 1e-12 for t1, t2 in zip(trace, trace[1:])), trace
    assert trace[-1] > trace[0] + 1.0, trace
    assert bf[3] - np.median(np.delete(bf, 3)) > 1.0, bf
    assert abs(F.objective([(S64, y, w)], bf, C) - trace[-1]) < 1e-9
    # two domains: the mean objective
    S2 = F.prepare_scores(S[::-1].astype(np.float16))
    bg, tr2 = F.fit_offsets([(S64, y, w), (S2, y[::-1], w[::-1])], grid, sweeps=3)
    assert tr2[-1] >= tr2[0]
    print(f"2. offset: ok (curva esatta su tutta la griglia, adattamento {trace[0]:.1f} -> {trace[-1]:.1f}, b3 {bf[3]:+.2f})")


# ------------------------------------------------------------------ 3./4. fake model
def fake_setup(tmp: Path, n_acdc_per_cond=6, n_bdd=10, n_map=12):
    import torch
    from fake_s2corr import FakeSW
    from mmhg.manifest import CS19_NAMES

    torch.manual_seed(0)
    model = FakeSW(CS19_NAMES[:7], CS19_NAMES).eval()
    clip = model.sem_seg_head.predictor.clip_model
    theta_pre = {}
    g = torch.Generator().manual_seed(1)
    for n, p in clip.named_parameters():
        q = p.detach().clone()
        if ".attn.q_proj." in n or ".attn.v_proj." in n or "in_proj" in n:
            q = q + 0.2 * torch.randn(q.shape, generator=g) * (q.std() + 1e-3)
        theta_pre[n] = q
    tpl = {"multi_domain": list(model.sem_seg_head.predictor.prompt_templates), "single": ["A photo of a {} in the scene"],
           "imagenet_select": ["itap of a {}.", "art of the {}."], "imagenet": ["a photo of the {}.", "a bad photo of a {}.", "a {}."]}
    info = {"min_size_test": 48, "max_size_test": 96, "unexpected_keys": 0}
    return model, theta_pre, tpl, info


def test_measure(tmp: Path):
    import torch
    from mmhg import domini_measure as DM

    model, theta_pre, tpl, info = fake_setup(tmp)
    corr_cfg = {"alphas": [0.0, 0.5], "templates": ["single", "imagenet"]}
    configs = DM.config_list(corr_cfg)
    assert [c["name"] for c in configs] == ["base", "t_single", "t_imagenet", "a0.5", "a0"], configs
    tp = {"attivo": True, "lambdas": [0.5, 0.0], "regole_fisse": {"u0": 0.0}, "classi_viste": [0, 1, 2, 8, 10, 11, 13],
          "min_pixel": 1, "min_quota": 0.5}
    extra = DM.extra_list(tp)
    assert [c["name"] for c in extra] == ["l0.5", "l0", "u0"], extra
    assert DM.extra_list({"attivo": False}) == [] and DM.expert_names(extra) == ["base", "l0.5", "l0"]
    corr = DM.Corrector(model, theta_pre, configs + extra, tpl)
    dr = corr.delta_report()
    assert dr["n_tensors"] == 2 * 4 + 1, dr               # 4 blocks x (q, v) + text in_proj
    assert corr.text_names == ["text.in_proj_weight"], corr.text_names
    corr.prepare_text()
    # the prior takes the seen classes from the base and the others from the expert at lambda 0
    for c in range(19):
        src = "base" if c in tp["classi_viste"] else "l0"
        assert torch.equal(corr.emb["u0"][c], corr.emb[src][c]), c
    assert not torch.equal(corr.emb["l0"], corr.emb["base"]) and corr.weights_are_released()
    found, _ = DD.scan(str(tmp / "zips"))
    items = DD.extract(found, str(tmp / "data"), log=lambda *_: None)
    man = DD.build_manifest(items, [0], 2)
    ds = DM.DomainImages(man["domains"]["bdd"]["items"], str(tmp / "data"), 48, 96, 8)
    chk = DM.code_check(corr, [ds[0], ds[1]], configs, torch.device("cpu"), extra=extra)
    assert chk["ok"], chk
    assert chk["text_lambda1_embedding"] <= 1e-6 and chk["text_restored"] and chk["text_effect_min"] > 1e-3, chk
    # a broken corrector must fail the check: weights not restored exactly
    k0 = next(iter(corr.ft))
    noise = 0.5 * torch.randn(corr.ft[k0].shape, generator=torch.Generator().manual_seed(3))
    corr.ft[k0] += noise                                   # random: a constant shift is cancelled by LayerNorm
    bad = DM.code_check(corr, [ds[0]], configs, torch.device("cpu"))
    assert not bad["ok"] and bad["worst"]["restore"] > 1e-4, bad
    corr.ft[k0] -= noise
    corr.alpha = None; corr.set_alpha(1.0)
    assert DM.code_check(corr, [ds[0]], configs, torch.device("cpu"))["ok"]
    out = tmp / "run"
    meta = {"configs": [c["name"] for c in configs], "domain_hash": DD.domain_hash(man, "bdd"), "sample_per_class": 8,
            "extra": [c["name"] for c in extra]}
    r1 = DM.measure_domain(corr, man["domains"]["bdd"]["items"], "bdd", str(tmp / "data"), str(out), configs, info, meta,
                           8, chunk=4, workers=0, device=torch.device("cpu"), log=lambda *_: None, extra=extra)
    assert r1["done"] == 10
    r2 = DM.measure_domain(corr, man["domains"]["bdd"]["items"], "bdd", str(tmp / "data"), str(out), configs, info, meta,
                           8, chunk=4, workers=0, device=torch.device("cpu"), log=lambda *_: None, extra=extra)
    assert r2["done"] == 0                                  # resumed: nothing to redo
    meta_other = dict(meta, extra=["l0.5"])
    assert not DM.chunk_meta_ok(DM.chunk_path(str(out), "bdd", 0), meta_other)   # other add-on: chunks are redone
    light = DM.load_light(str(out), "bdd", meta)
    assert light["conf_x"].shape == (10, 3, 19, 19) and light["stats"].shape == (10, 3, 2, 19)
    items_b = man["domains"]["bdd"]["items"]
    for i, it in enumerate(items_b):                        # statistics cover every pixel (no labels involved)
        lab = np.asarray(Image.open(tmp / "data" / it["label"]))
        assert np.allclose(light["stats"][i, :, 0].sum(-1), lab.size), i
        assert (light["stats"][i, :, 1] <= light["stats"][i, :, 0] + 1e-9).all()      # normalized entropy <= 1
        assert light["conf_x"][i].sum(axis=(1, 2)).tolist() == [int((lab != 255).sum())] * 3
    assert (light["conf0"] != light["conf_x"][:, 1]).any()  # the lambda 0 expert changes some pixels
    # second pass: a mix taking every class from one expert reproduces that expert exactly
    experts = DM.expert_names(extra)
    mix = {"A": corr.mix_embedding([0] * 19, experts), "B": corr.mix_embedding([2] * 19, experts)}
    mmeta = {"domain_hash": meta["domain_hash"], "extra": meta["extra"], "assign_hash": "prova"}
    m1 = DM.measure_mix(corr, items_b, "bdd", str(tmp / "data"), str(out), mix, "0", info, mmeta, 8, chunk=4,
                        workers=0, device=torch.device("cpu"), log=lambda *_: None)
    m2 = DM.measure_mix(corr, items_b, "bdd", str(tmp / "data"), str(out), mix, "0", info, mmeta, 8, chunk=4,
                        workers=0, device=torch.device("cpu"), log=lambda *_: None)
    assert m1["done"] == 10 and m2["done"] == 0
    mx = DM.load_mix(str(out), "bdd", mmeta)
    hv = np.array([it["halves"]["0"] for it in items_b])
    assert [str(x) for x in mx["ids"]] == [it["id"] for it in items_b]
    assert (mx["conf_mix"][hv == "A"] == light["conf0"][hv == "A"]).all()
    assert (mx["conf_mix"][hv == "B"] == light["conf_x"][hv == "B", 1]).all()
    raw = DM.load_domain(str(out), "bdd", meta)
    assert raw["conf"].shape == (10, len(configs), 19, 19)
    # confusion totals = valid pixels; left part inside the whole
    for i, it in enumerate(man["domains"]["bdd"]["items"]):
        lab = np.asarray(Image.open(tmp / "data" / it["label"]))
        assert raw["conf"][i].sum(axis=(1, 2)).tolist() == [int((lab != 255).sum())] * len(configs)
    assert (raw["conf_left"] <= raw["conf"]).all()
    # sampled weights reproduce the class pixel counts of each image
    for i in range(10):
        m = raw["s_img"] == i
        gt_w = np.bincount(raw["s_y"][m], weights=raw["s_w"][m], minlength=19)
        assert np.allclose(gt_w, raw["conf"][i, 0].sum(1)), i
    # base sampled scores agree with the full-resolution argmax at the sampled pixels
    pred_s = np.argmax(raw["s_scores"][:, 0, :].astype(np.float64) + F.tie_break(19), 1)
    conf_s = F.weighted_conf(raw["s_y"].astype(int), pred_s, raw["s_w"].astype(float), 19)
    conf_f = raw["conf"][:, 0].sum(0)
    assert abs(F.miou(conf_s) - F.miou(conf_f)) < 15, (F.miou(conf_s), F.miou(conf_f))
    print(f"3. misura: ok (controllo del codice {chk['worst']}, ripresa, matrici e pixel campionati coerenti)")


def write_cfg(tmp: Path, counts, approved=True) -> Path:
    cfg = yaml.safe_load(open(ROOT / "configs" / "domini.yaml"))
    cfg["paths"] = {"s2corr_repo": str(tmp / "s2"), "zips": str(tmp / "zips"), "data": str(tmp / "data"),
                    "manifest": str(tmp / "manifest.json"), "out": str(tmp / "run_flow")}
    cfg["model"]["eva_weights"] = str(tmp / "w" / "eva.pt")
    cfg["model"]["checkpoint"] = str(tmp / "w" / "ck.pth")
    cfg["model"]["device"] = "cpu"
    for d, n in counts.items():
        cfg["domains"][d]["expected"] = n
    cfg["corrections"]["alphas"] = [0.0, 0.5]
    cfg["corrections"]["templates"] = ["single", "imagenet"]
    cfg["corrections"]["sample_per_class"] = 8
    cfg["corrections"]["offset_grid"] = [-3.0, 3.0, 0.25]
    cfg["corrections"]["offset_sweeps"] = 2
    cfg["analysis"]["bootstrap"] = 200
    cfg["halves"]["acdc_block"] = 2
    cfg["regola"]["approvata"] = approved
    cfg["regola"]["riproduzione_tolleranza"] = 100.0      # the fake model is random: let the report print the table
    cfg["testo_per_classe"]["lambdas"] = [0.5, 0.0]
    cfg["testo_per_classe"]["min_pixel"] = 50
    p = tmp / f"domini_{'ok' if approved else 'no'}.yaml"
    p.write_text(yaml.safe_dump(cfg, allow_unicode=True))
    return p


def run_flow(tmp: Path):
    import importlib.util

    import torch
    from mmhg import domini_measure as DM

    spec = importlib.util.spec_from_file_location("domini_script", ROOT / "scripts" / "domini.py")
    SD = importlib.util.module_from_spec(spec); spec.loader.exec_module(SD)
    model, theta_pre, tpl, info = fake_setup(tmp)
    (tmp / "w").mkdir(exist_ok=True)
    counts = {"acdc": 24, "bdd": 10, "mapillary": 12}
    p_no = write_cfg(tmp, counts, approved=False)
    p_ok = write_cfg(tmp, counts, approved=True)
    from mmhg.config import load_yaml
    cfg_no, cfg = load_yaml(p_no), load_yaml(p_ok)
    # dati: no weights here, so the step extracts, writes the manifest and says "not ready"
    SD.ensure_weights = lambda c, z: {"eva": True, "checkpoint": True}
    assert SD.cmd_dati(cfg) == 0
    man = DD.load_manifest(cfg["paths"]["manifest"])
    assert all(man["domains"][d]["n"] == counts[d] for d in DD.DOMAINS)
    try:
        SD.cmd_misura(cfg_no)
        raise AssertionError("misura must refuse an unapproved rule")
    except SystemExit as e:
        assert "non è ancora approvata" in str(e)
    DM.build_official = lambda c: (model, None, theta_pre, info)
    DM.template_sets = lambda official: tpl
    rc = SD.cmd_misura(cfg)
    assert rc == 0, rc
    rep = (Path(cfg["paths"]["out"]) / "analisi" / "report.md").read_text()
    assert "DECISIONE:" in rep and "Base S²-Corr" in rep and "DECISIONE TESTO:" in rep
    R = json.loads((Path(cfg["paths"]["out"]) / "analisi" / "risultati.json").read_text())
    assert set(R["split0"]["per_domain"]) == {"offset", "interpolazione", "modelli", "tutte"}
    assert set(R["testo"]["per_domain"]) == set(DD.DOMAINS) and "mix" in R["testo"]["mean"]
    scelte = json.loads((Path(cfg["paths"]["out"]) / "testo" / "scelte.json").read_text())
    assert set(scelte) == set(DD.DOMAINS) and all(len(v["choices"]["A"]) == 19 for v in scelte.values())
    assert SD.cmd_misura(cfg) == 0                          # rerun: everything resumed, same choices, same report
    cfg3 = load_yaml(p_ok); cfg3["testo_per_classe"]["min_quota"] = 0.25
    try:
        SD.cmd_analisi(cfg3)
        raise AssertionError("analisi must refuse an add-on changed after registration")
    except SystemExit as e:
        assert "cambiato dopo la registrazione" in str(e)
    # a changed rule after registration is refused
    cfg2 = load_yaml(p_ok); cfg2["regola"]["avanti"] = 2.0
    try:
        SD.cmd_analisi(cfg2)
        raise AssertionError("analisi must refuse a rule changed after registration")
    except SystemExit as e:
        assert "cambiato dopo la registrazione" in str(e)
    print("4. flusso misura + analisi: ok; report del modello finto (numeri senza significato):")
    print("   " + rep.replace("\n", "\n   "))
    return R


def test_decisions():
    from mmhg import domini_analysis as DA

    def R_with(means, ci_lo, glob, repro=True):
        pd = {f: {k: {"transfer": means[f], "within": means[f], "ci": [ci_lo[f], 9.0]} for k in ("acdc", "bdd", "mapillary")}
              for f in DA.FAMILIES}
        for f in DA.FAMILIES:
            pd[f]["_mean"] = {"transfer": means[f], "within": means[f], "ci": [0, 0]}
        return {"repro_ok": repro, "split0": {"per_domain": pd, "global": {f: {"_mean": glob[f]} for f in DA.FAMILIES}}}

    rule = {"avanti": 3.0, "stop": 1.0, "ic_domini_minimi": 2, "parte_specifica": 1.0}
    z = {f: 0.0 for f in DA.FAMILIES}
    d = DA.decide(R_with({**z, "tutte": 4.0}, {**z, "tutte": 0.5}, {**z, "tutte": 1.0}), rule)
    assert d["label"] == "AVANTI (per dominio)", d
    d = DA.decide(R_with({**z, "tutte": 4.0}, {**z, "tutte": 0.5}, {**z, "tutte": 3.5}), rule)
    assert d["label"] == "AVANTI (globale)", d
    d = DA.decide(R_with({**z, "tutte": 4.0}, {**z, "tutte": -0.5}, {**z, "tutte": 1.0}), rule)
    assert d["label"] == "DEBOLE", d
    d = DA.decide(R_with({**z, "offset": 2.0}, {**z, "offset": 0.5}, z), rule)
    assert d["label"] == "DEBOLE", d
    d = DA.decide(R_with({**z, "offset": 0.9}, {**z, "offset": 0.5}, z), rule)
    assert d["label"] == "STOP", d
    d = DA.decide(R_with({**z, "tutte": 9.0}, {**z, "tutte": 5.0}, z, repro=False), rule)
    assert d["label"] == "RIPRODUZIONE NON RIUSCITA", d
    print("5. regola di decisione: ok (AVANTI per dominio / globale, DEBOLE, STOP, riproduzione non riuscita)")


def synthetic_raw(dom, items, cfg_names, rng, bias):
    """Measured arrays without a model: every pixel is 'sampled' (weight 1), so full and sampled numbers agree.
    bias(dom, cfg_name) -> per-class score shift [19]; base scores favour the true class."""
    C, n_px = 19, 300
    conf = np.zeros((len(items), len(cfg_names), C, C), np.int64)
    conf_l = np.zeros_like(conf)
    s_img, s_y, s_w, s_scores = [], [], [], []
    for i, it in enumerate(items):
        pr = np.r_[np.full(7, 0.09), np.full(12, 0.03)]
        y = rng.choice(C, n_px, p=pr / pr.sum())
        noise = rng.normal(0, 1.0, (n_px, C))
        left = np.arange(n_px) < n_px // 2
        sc = np.zeros((n_px, len(cfg_names), C), np.float16)
        for j, nm in enumerate(cfg_names):
            S = noise.copy(); S[np.arange(n_px), y] += 2.0
            S = S + bias(dom, nm)
            sc[:, j, :] = S.astype(np.float16)
            pred = np.argmax(sc[:, j, :].astype(np.float64) + F.tie_break(C), 1)
            conf[i, j] = np.bincount(y * C + pred, minlength=C * C).reshape(C, C)
            conf_l[i, j] = np.bincount(y[left] * C + pred[left], minlength=C * C).reshape(C, C)
        s_img.append(np.full(n_px, i, np.int32)); s_y.append(y.astype(np.uint8)); s_w.append(np.ones(n_px, np.float32))
        s_scores.append(sc)
    return {"ids": np.array([it["id"] for it in items]), "conf": conf, "conf_left": conf_l, "s_img": np.concatenate(s_img),
            "s_y": np.concatenate(s_y), "s_w": np.concatenate(s_w), "s_scores": np.concatenate(s_scores)}


def test_analysis_known_effects(tmp: Path):
    """Known effects: rider under-scored in ACDC only (offsets fix it there); alpha 0.5 helps BDD only."""
    from mmhg import domini_analysis as DA
    from mmhg import domini_measure as DM

    rng = np.random.default_rng(5)
    items = {"acdc": [{"id": f"acdc/{c}/S{j % 5}/S{j % 5}_frame_{j:06d}", "condition": c, "sequence": f"S{j % 5}",
                       "stem": f"S{j % 5}_frame_{j:06d}"} for c in DD.CONDITIONS for j in range(30)],
             "bdd": [{"id": f"bdd/{j:04x}-{j:04x}", "condition": "", "sequence": "", "stem": f"{j:04x}-{j:04x}"} for j in range(100)],
             "mapillary": [{"id": f"mapillary/m{j}", "condition": "", "sequence": "", "stem": f"m{j}"} for j in range(100)]}
    man = DD.build_manifest(items, [0, 1, 2], acdc_block=3)
    names = [c["name"] for c in DM.config_list({"alphas": [0.0, 0.5], "templates": ["single"]})]

    def bias(dom, nm):
        b = np.zeros(19)
        if dom == "acdc":
            b[12] -= 2.5                                    # rider under-scored everywhere in ACDC
        if dom == "bdd" and nm == "a0.5":
            b[[3, 4, 5]] += 0.0; b[12] += 0.0
        return b

    out = tmp / "synthetic"
    metas = {}
    for dom in DD.DOMAINS:
        raw = synthetic_raw(dom, man["domains"][dom]["items"], names, rng, bias)
        if dom == "bdd":                                   # alpha 0.5 is truly better on BDD: fewer errors
            j = names.index("a0.5")
            for i in range(len(raw["ids"])):
                m = raw["s_img"] == i
                y = raw["s_y"][m].astype(int)
                fix = rng.random(len(y)) < 0.3
                sc = raw["s_scores"][m].astype(np.float64)
                sc[np.arange(len(y))[fix], j, y[fix]] += 3.0
                raw["s_scores"][m] = sc.astype(np.float16)
                pred = np.argmax(sc[:, j, :] + F.tie_break(19), 1)
                raw["conf"][i, j] = np.bincount(y * 19 + pred, minlength=361).reshape(19, 19)
                left = np.arange(len(y)) < len(y) // 2
                raw["conf_left"][i, j] = np.bincount(y[left] * 19 + pred[left], minlength=361).reshape(19, 19)
        meta = {"configs": names, "domain_hash": DD.domain_hash(man, dom), "sample_per_class": 8}
        metas[dom] = meta
        p = DM.chunk_path(str(out), dom, 0)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **raw, meta=np.array(json.dumps(meta)))
    cfg = yaml.safe_load(open(ROOT / "configs" / "domini.yaml"))
    cfg["paths"]["out"] = str(out)
    cfg["analysis"]["bootstrap"] = 300
    cfg["corrections"]["offset_sweeps"] = 3
    cfg["regola"]["riproduzione_tolleranza"] = 100.0
    R = DA.analyse(cfg, man, metas, log=lambda *_: None)
    pd = R["split0"]["per_domain"]
    off_acdc, off_bdd = pd["offset"]["acdc"]["transfer"], pd["offset"]["bdd"]["transfer"]
    it_bdd, it_map = pd["interpolazione"]["bdd"]["transfer"], pd["interpolazione"]["mapillary"]["transfer"]
    assert off_acdc > 2.0 and abs(off_bdd) < off_acdc / 2, (off_acdc, off_bdd)
    assert it_bdd > 2.0 and abs(it_map) < 1.0, (it_bdd, it_map)
    assert pd["interpolazione"]["bdd"]["choice_A"]["config"] == "a0.5"
    assert pd["offset"]["acdc"]["choice_A"]["offsets"][12] > 1.0
    assert all(pd[f][k]["within"] >= pd[f][k]["transfer"] - 1.0 for f in DA.FAMILIES for k in DD.DOMAINS)
    pc = np.array(R["per_class"]["acdc"]) * 100
    assert int(np.argmax(pc)) == 12, pc
    print(f"6. analisi con effetti noti: ok (offset ACDC {off_acdc:+.1f}, BDD {off_bdd:+.1f}; interpolazione BDD "
          f"{it_bdd:+.1f}, Mapillary {it_map:+.1f}; rider il più aiutato in ACDC)")
    print("   " + DA.short_report(R).replace("\n", "\n   "))


def test_text_addon():
    from mmhg import domini_testo as DT

    # choice: lowest mean entropy among candidates with enough pixels (>= min_pixels and >= min_keep x base)
    C = 19
    st = np.zeros((1, 3, 2, C))
    st[0, :, 0, :] = 5000.0
    st[0, :, 1, :] = 0.5 * 5000                              # every candidate: mean entropy 0.5
    st[0, 1, 1, 0] = 0.3 * 5000                              # class 0: candidate 1 better ...
    st[0, 2, 0, 0], st[0, 2, 1, 0] = 2000.0, 0.1 * 2000      # ... candidate 2 even better, but too few pixels
    st[0, 0, 0, 1] = 500.0                                   # class 1: the base predicts it too rarely -> base
    st[0, 1, 1, 1] = 0.1 * 5000
    st[0, 1, 1, 2] = st[0, 2, 1, 2] = 0.2 * 5000             # class 2: tie -> the lower index
    st[0, 1, 1, 3] = 0.6 * 5000                              # class 3: the base is the best
    ch = DT.choose_entropy(st, 1000, 0.5)
    assert ch[:4] == [1, 0, 1, 0] and ch[4:] == [0] * 15, ch
    # analysis: a mix that fixes 60% of rider pixels taken for person, in every domain; priors do nothing
    rng = np.random.default_rng(11)

    def dom_data(n, effect, prior_effect):
        conf0 = np.zeros((n, C, C)); conf_x = np.zeros((n, 3, C, C)); conf_mix = np.zeros((n, C, C))
        for i in range(n):
            cm = np.diag(rng.integers(200, 400, C).astype(float))
            cm[12, 12] = 40.0; cm[12, 11] = 160.0             # rider mostly taken for person
            cm += rng.integers(0, 6, (C, C))
            mixed = cm.copy(); mv = np.floor(effect * cm[12, 11]); mixed[12, 11] -= mv; mixed[12, 12] += mv
            pri = cm.copy(); mp = np.floor(prior_effect * cm[12, 11]); pri[12, 11] -= mp; pri[12, 12] += mp
            conf0[i], conf_mix[i] = cm, mixed
            conf_x[i, 0], conf_x[i, 1], conf_x[i, 2] = cm, cm, pri
        halves = ["A" if i % 2 == 0 else "B" for i in range(n)]
        groups = [f"g{i // 2}" for i in range(n)]
        return {"conf0": conf0, "conf_x": conf_x, "conf_mix": conf_mix, "halves": halves, "groups": groups,
                "choices": {"A": [0] * 12 + [1] + [0] * 6, "B": [0] * 12 + [2] + [0] * 6}}

    rule = {"testo_soglia": 1.0, "testo_nuovo": 0.5}
    names_x, experts = ["l0.5", "l0", "u0"], ["base", "l0.5", "l0"]
    seen = [0, 1, 2, 8, 10, 11, 13]
    per = {k: dom_data(60, 0.6, 0.0) for k in DD.DOMAINS}
    R = DT.analyse_text(per, names_x, experts, ["u0"], seen, 300, rng)
    direct = float(np.mean([F.miou(per[k]["conf_mix"].sum(0)) - F.miou(per[k]["conf0"].sum(0)) for k in DD.DOMAINS]))
    assert abs(R["mean"]["mix"]["mean"] - direct) < 0.3, (R["mean"]["mix"], direct)
    assert R["mean"]["mix"]["mean"] > 2.0 and R["mean"]["mix"]["ci"][0] > 0
    assert DT.decide_text(R, rule, True)["label"] == "TIENE ED È NUOVA"
    assert DT.decide_text(R, rule, False)["label"] == "NON SI LEGGE"
    assert R["per_domain"]["acdc"]["choices"]["A"] == {"rider": "l0.5"}
    # rider (unseen) gains the most; person (seen) gains a little too, as its false positives drop
    top = list(R["per_class_mean"]["top"])
    assert R["per_class_mean"]["unseen"] > 0 and top[0] == "rider", R["per_class_mean"]
    per2 = {k: dom_data(60, 0.6, 0.6) for k in DD.DOMAINS}   # the fixed prior does the same: not new
    R2 = DT.analyse_text(per2, names_x, experts, ["u0"], seen, 300, rng)
    assert DT.decide_text(R2, rule, True)["label"] == "TIENE, MA NON BATTE LE REGOLE FISSE"
    per3 = {k: dom_data(60, 0.0, 0.0) for k in DD.DOMAINS}   # no effect
    R3 = DT.analyse_text(per3, names_x, experts, ["u0"], seen, 300, rng)
    assert DT.decide_text(R3, rule, True)["label"] == "NON TIENE" and abs(R3["mean"]["mix"]["mean"]) < 1e-9
    R["decision"] = DT.decide_text(R, rule, True)
    print(f"7. testo per classe: ok (scelta per entropia; effetto noto {R['mean']['mix']['mean']:+.1f}, "
          f"diretto {direct:+.1f}; decisioni TIENE/NON NUOVA/NON TIENE)")
    print("   " + "\n   ".join(DT.report_lines(R)))


def main():
    tmp = Path(tempfile.mkdtemp(prefix="domini_test_"))
    try:
        test_data(tmp)
        test_offsets()
        test_measure(tmp)
        run_flow(tmp)
        test_decisions()
        test_analysis_known_effects(tmp)
        test_text_addon()
        print("TUTTE LE PROVE PASSATE")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
