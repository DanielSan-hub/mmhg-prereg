#!/usr/bin/env python
"""MMHG pipeline on the GPU machine: the runs of the preregistration of 2026-12-06
(pilot J vs E, margin check E1, full experiment) on top of the v2 steps (E0, E1).
The stage runner ./mmhg.sh calls these steps in order; see README.md.

Preregistration steps (configs/prereg.yaml):
  pairs, regions                      competitor k of each class (base on T), frozen regions on the probes
  pilot_block, pilot_measure, pilot_report        pilot: does alpha J predict E(alpha)?
  train_full                          second seed + haze + jpeg adapters (only after E1 = CONTINUE)
  signatures                          E (alpha 0.5, 1), J by block, random partition, on the 64 probes
  collect_full, centroids, selector_dev, block_test    development data, selector, block test
  freeze, collect_verification, final_report           verification (Cityscapes val, opened once)
  status                              what is done and what comes next

v2 steps:

  python scripts/run.py manifest          --config C   # freeze T/R/V/P (once, before any target)
  python scripts/run.py labels            --config C   # CS-7 labels remapped to 0..6
  python scripts/run.py e0                --config C   # integrity checks, must pass
  python scripts/run.py profile           --config C   # 100 steps + 5 inferences -> GPU-hour estimate
  python scripts/run.py train_adapters    --config C
  python scripts/run.py build_signatures  --config C
  python scripts/run.py collect_utilities --config C
  python scripts/run.py e1_report         --config C

Optional steps, after E1 (never part of the oracle library nor of the plan's decision):
  python scripts/run.py train_extras      --config C   # seed replicas listed under `extras.replicas`
  python scripts/run.py collect_extras    --config C   # replicas + fusion/interpolation (B2) on V; then e1_report again
  python scripts/run.py collect_ov        --config C   # larger test vocabulary on SOURCE images (measure only)
  python scripts/run.py ov_report         --config C

Exploratory, after the margin check of 2026-12-09 (outside the preregistration, decides nothing in it):
  python scripts/run.py class_gate        --config C   # do per-class gains repeat between halves of V?
  python scripts/run.py classes19         --config C   # 19 classes: per-class gains, routing chosen on R (GPU)
  python scripts/run.py classes19_report  --config C
  python scripts/run.py classes19_text    --config C   # 19 classes: per-class text-encoder strength (GPU)
  python scripts/run.py classes19_text_report --config C
  python scripts/run.py classes19_compare --config C   # novelty reading of both (CPU, seconds)

Options: --weights PATH overrides base.weights ("" = head from scratch, EVA
pretrained: plumbing checks only). --dry-run runs every step on a few images /
steps into <out>/dryrun and stamps every report DRY-RUN (not a result).
The base trained on T only comes from scripts/train_base_T.py (docs/BASELINE.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mmhg import manifest as M  # noqa: E402
from mmhg import transforms as TF  # noqa: E402
from mmhg.guard import SourceOnlyGuard, TargetAccessError  # noqa: E402

DRY = {"steps": 5, "images_per_split": 4, "probes": 8, "profile_steps": 5}


# --------------------------------------------------------------------------- config helpers
def _expand(x):
    from mmhg.config import expand_env
    return expand_env(x)


def load_cfg(p, args=None):
    with open(p) as f:
        cfg = _expand(yaml.safe_load(f))
    cfg["_hash"] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:12]
    cfg["_path"] = str(p)
    cfg["_dry"] = bool(args and args.dry_run)
    if args is not None and args.weights is not None:
        cfg["base"]["weights"] = args.weights
    return cfg


def out_dir(cfg) -> Path:
    d = Path(cfg["paths"]["out"]) / ("dryrun" if cfg["_dry"] else "")
    d.mkdir(parents=True, exist_ok=True)
    return d


def banner(cfg):
    return "DRY-RUN — prova di funzionamento su pochi dati/step: nessun valore è un risultato" if cfg["_dry"] else None


def guard(cfg):
    """Development guard: targets AND the verification set (Cityscapes val) cannot be opened."""
    from mmhg.s2corr_bridge import verification_roots
    return SourceOnlyGuard(list(cfg["paths"]["target_roots"]) + verification_roots(cfg["paths"]["cityscapes_root"]))


def verify_guard(cfg):
    """Verification steps only: Cityscapes val is readable, the targets still are not."""
    return SourceOnlyGuard(cfg["paths"]["target_roots"])


def git_rev(repo):
    try:
        return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def file_sha256(path: str) -> str:
    """sha256 of a (large) file, cached next to the output dir by (path, size, mtime)."""
    if not path:
        return "none(from-scratch)"
    st = os.stat(path)
    cache = Path(os.path.dirname(os.path.abspath(path))) / ".sha256_cache.json"
    key = f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"
    try:
        c = json.loads(cache.read_text())
    except Exception:
        c = {}
    if key not in c:
        c[key] = M.sha256_file(path)
        try:
            cache.write_text(json.dumps(c))
        except OSError:
            pass
    return c[key]


def source_names(cfg):
    with open(Path(cfg["paths"]["s2corr_repo"]) / cfg["vocabulary"]["source_json"]) as f:
        return json.load(f)


def model_opts(cfg):
    b = cfg["base"]
    opts = ["SEED", "0",           # same LoRA init / scratch head in every process (detectron2 default is random)
            "MODEL.SEM_SEG_HEAD.CACHE_DIR", b["eva_weights"],
            "MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON", cfg["vocabulary"]["source_json"],
            "MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON", cfg["vocabulary"]["source_json"]]
    return opts + list(b.get("opts", []))


def load_model(cfg):
    import torch
    from mmhg import s2corr_bridge as B
    torch.set_float32_matmul_precision("high")      # as official train_net.main (TF32 on Ampere/Ada)
    if not os.path.isfile(cfg["base"]["eva_weights"]):
        sys.exit(f"EVA weights not found: {cfg['base']['eva_weights']}")
    w = cfg["base"]["weights"]
    if w and not os.path.isfile(w):
        sys.exit(f"base weights not found: {w}")
    model, _ = B.build_model(cfg["paths"]["s2corr_repo"], cfg["base"]["config"], w, model_opts(cfg),
                             device=cfg["base"].get("device", "cuda"))
    torch.backends.cudnn.benchmark = False          # default_setup turned it on (CUDNN_BENCHMARK: True)
    B.set_vocabulary(model, source_names(cfg))
    return model


def all_candidates(cfg):
    return list(cfg["adapters"]["library"]) + list(cfg["adapters"].get("baselines", []))


def extras_of(cfg):
    """(replicas, mixtures) of the optional `extras` section."""
    e = cfg.get("extras") or {}
    return list(e.get("replicas") or []), list(e.get("mixtures") or [])


def mixture_table(cfg, with_ov=False):
    """{mixture id: {component: weight}}; with_ov adds the strength grid of the open-vocabulary diagnostic."""
    mix = {str(x["id"]): {str(k): float(v) for k, v in x["weights"].items()} for x in extras_of(cfg)[1]}
    if with_ov:
        for comp, ws in ((cfg.get("ov_diagnostic") or {}).get("strengths") or {}).items():
            for w in ws:
                spec = {str(comp): float(w)}
                if spec not in mix.values():
                    mix[f"{comp}@{float(w):g}"] = spec
    return mix


def ov_cfg(cfg):
    o = dict(cfg.get("ov_diagnostic") or {})
    if o:
        o.setdefault("split", "V"); o.setdefault("variants", ["clean"]); o.setdefault("max_images", None)
    return o


def ov_names(cfg):
    with open(Path(cfg["paths"]["s2corr_repo"]) / ov_cfg(cfg)["vocabulary_json"]) as f:
        return [str(n) for n in json.load(f)]


def ov_ids(cfg, m):
    """Images of the open-vocabulary diagnostic: the whole split, or a fixed pseudo-random subset of it."""
    o = ov_cfg(cfg)
    ids = list(m["splits"][o["split"]])
    if cfg["_dry"]:
        return ids[:DRY["images_per_split"]]
    if o["max_images"] and len(ids) > int(o["max_images"]):
        ids = sorted(sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:int(o["max_images"])])
    return ids


def steps_of(cfg):
    return DRY["steps"] if cfg["_dry"] else int(cfg["adapters"]["steps"])


def split_ids(cfg, m, split):
    ids = list(m["splits"][split])
    return ids[:DRY["images_per_split"]] if cfg["_dry"] else ids


def n_workers():
    from mmhg.s2corr_bridge import default_workers
    return default_workers()


def common_meta(cfg, m):
    from mmhg import probes as P
    return {"config_hash": cfg["_hash"], "dry_run": cfg["_dry"], "manifest_hash": m["manifest_hash"],
            "probe_order_hash": m["probe_order_hash"], "s2corr_commit": git_rev(cfg["paths"]["s2corr_repo"]),
            "base_weights": cfg["base"]["weights"], "base_sha256": file_sha256(cfg["base"]["weights"]),
            "eva_sha256": file_sha256(cfg["base"]["eva_weights"]), "backbone": cfg["base"]["backbone"],
            "vocab_hash": P.vocab_hash(source_names(cfg)), "rank": cfg["adapters"]["rank"],
            "alpha": cfg["adapters"]["alpha"]}


def logits_fn(model):
    from mmhg import s2corr_bridge as B

    def f(img):
        return B.predict_logits(model, img).float().cpu()
    return f


# --------------------------------------------------------------------------- steps
def cmd_manifest(cfg, a):
    if os.path.exists(cfg["paths"]["manifest"]) and not a.force:
        m = M.load_manifest(cfg["paths"]["manifest"])
        print(f"manifest already frozen: {cfg['paths']['manifest']} ({m['manifest_hash'][:12]})")
    else:
        with guard(cfg):
            items = M.scan_cityscapes_train(cfg["paths"]["cityscapes_root"])
            if len(items) != 2975:
                print(f"WARNING: found {len(items)} Cityscapes train images (expected 2975)")
            m = M.build_manifest(items, seed=cfg["manifest"]["seed"], n_probes=cfg["manifest"]["n_probes"],
                                 hash_files=True, source_root=cfg["paths"]["cityscapes_root"])
        M.write_frozen(m, cfg["paths"]["manifest"], force=a.force)
        print(json.dumps({k: m[k] for k in ("counts", "cities", "class_coverage", "manifest_hash")}, indent=1))
    vp = cfg["paths"].get("verification")
    if vp:
        if os.path.exists(vp) and not a.force:
            v = json.loads(Path(vp).read_text())
            print(f"verification list already frozen: {vp} ({v['n']} images, {v['hash'][:12]})")
        else:
            ids = M.scan_cityscapes_val_ids(cfg["paths"]["cityscapes_root"])     # file names only: no image is opened
            exp = int((cfg.get("verification") or {}).get("expected_images", 500))
            if len(ids) != exp:
                print(f"WARNING: found {len(ids)} Cityscapes val images (expected {exp})")
            v = M.verification_record(ids, train_cities=sorted({M.city_of(i) for s_ in ("T", "R", "V") for i in m["splits"][s_]}))
            Path(vp).parent.mkdir(parents=True, exist_ok=True)
            Path(vp).write_text(json.dumps(v, indent=1))
            print(f"verification list frozen: {v['n']} images, cities {v['cities']} ({v['hash'][:12]})")


def cmd_labels(cfg, a):
    from mmhg import s2corr_bridge as B
    m = M.load_manifest(cfg["paths"]["manifest"])
    with guard(cfg):
        n = B.prepare_cs7_labels(m, cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"])
    print(f"wrote {n} label files")


def cmd_e0(cfg, a):
    """Integrity checks (plan §7 E0 + mandate 'Controlli indispensabili')."""
    import torch
    from mmhg import s2corr_bridge as B
    from mmhg.budget import ForwardCounter
    torch.use_deterministic_algorithms(True, warn_only=True)
    rep = {**{k: v for k, v in common_meta(cfg, M.load_manifest(cfg["paths"]["manifest"])).items()}, "checks": {}}
    ok = rep["checks"]
    m = M.load_manifest(cfg["paths"]["manifest"]); ok["manifest_valid"] = True
    with guard(cfg):
        model = load_model(cfg)
        L = logits_fn(model)
        ids = m["splits"]["V"][:2]
        imgs = [B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], i)[0] for i in ids]
        ref = [L(x) for x in imgs]
        ref2 = [L(x) for x in imgs]
        d_base = max(float((r - s).abs().max()) for r, s in zip(ref, ref2))
        ok["base_repeat_max_abs_diff"] = d_base
        exact = d_base == 0.0
        tol = 0.0 if exact else max(1e-5, 10 * d_base)
        rep["comparison"] = "bitwise" if exact else f"allclose(atol={tol:g}) because repeated base inference is not bitwise stable"

        def same(x, y):
            return bool(torch.equal(x, y)) if exact else bool(torch.allclose(x, y, atol=tol, rtol=0))

        cands = [c["id"] for c in all_candidates(cfg)]
        bank = B.install_lora(model, cands, cfg["adapters"]["rank"], cfg["adapters"]["alpha"])
        ok["lora_projections"] = len(bank.layers)
        noop = [L(x) for x in imgs]
        ok["noop_equal_base"] = all(same(r, s) for r, s in zip(ref, noop))
        # perturb two candidates, then check A->B->A and reset
        g = torch.Generator().manual_seed(0)
        for l in bank.layers.values():
            for c in cands[:2]:
                l.B[c].data.copy_(torch.randn(l.B[c].shape, generator=g) * 1e-2)
        bank.activate(cands[0]); a1 = L(imgs[0])
        bank.activate(cands[1]); b1 = L(imgs[0])
        bank.activate(cands[0]); a2 = L(imgs[0])
        bank.activate(None); z = L(imgs[0])
        ok["candidate_changes_output"] = not same(a1, ref[0])
        ok["switch_A_B_A_equal"] = same(a1, a2)
        ok["reset_to_noop_equal_base"] = same(z, ref[0])
        ok["candidates_differ"] = not same(a1, b1)
        for l in bank.layers.values():
            for c in cands[:2]:
                l.B[c].data.zero_()
        # vocabulary cache isolation
        names7 = source_names(cfg)
        with open(Path(cfg["paths"]["s2corr_repo"]) / "datasets/cityscapes_19.json") as f:
            names19 = json.load(f)
        o7 = L(imgs[0]); B.set_vocabulary(model, names19); o19 = L(imgs[0])
        B.set_vocabulary(model, names7); o7b = L(imgs[0])
        ok["vocab_switch_changes_channels"] = o19.shape[0] == len(names19) and o7.shape[0] == len(names7)
        ok["vocab_roundtrip_equal"] = same(o7, o7b)
        pr = B.predictor_of(model)
        pr.test_class_texts = pr.normalize_class_texts(names19)   # official path, no cache clear
        stale = L(imgs[0])
        ok["official_cache_is_vocab_blind (expected True)"] = stale.shape[0] == len(names7)
        B.set_vocabulary(model, names7)
        # vocabulary order: permute class order with a fresh cache, un-permute, compare
        perm = list(range(len(names7)))[::-1]
        B.set_vocabulary(model, [names7[i] for i in perm]); op = L(imgs[0])
        B.set_vocabulary(model, names7)
        inv = torch.empty_like(op)
        inv[perm] = op
        ok["vocab_order_max_abs_diff (measurement, not a pass/fail)"] = float((inv - o7).abs().max())
        # forward count: encode_dense bypasses visual.forward, so count passes through block 0
        fc = ForwardCounter(pr.clip_model.visual.blocks[0])
        L(imgs[0]); ok["visual_tower_batched_passes_per_image"] = fc.n; fc.close()
        # LoRA trainable parameters are exactly the candidate's A/B
        n_tr = sum(p.numel() for p in bank.trainable(cands[0]))
        n_req = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ok["only_lora_trainable"] = n_tr == n_req
        bank.activate(None)
    try:
        with guard(cfg):
            open(os.path.join(cfg["paths"]["target_roots"][0], "probe_access_test"), "rb")
        ok["guard_blocks_targets"] = False
    except TargetAccessError:
        ok["guard_blocks_targets"] = True
    except FileNotFoundError:
        ok["guard_blocks_targets"] = False
    must = ["noop_equal_base", "candidate_changes_output", "switch_A_B_A_equal", "reset_to_noop_equal_base",
            "candidates_differ", "vocab_switch_changes_channels", "vocab_roundtrip_equal", "guard_blocks_targets",
            "only_lora_trainable"]
    rep["failed"] = [k for k in must if ok.get(k) is not True]
    rep["passed"] = not rep["failed"]
    name = "e0_report_scratch.json" if not cfg["base"]["weights"] else "e0_report.json"
    path = out_dir(cfg) / name
    path.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
    if not rep["passed"]:
        sys.exit(f"E0 FAILED {rep['failed']}: do not run later steps")


def cmd_profile(cfg, a):
    from mmhg import s2corr_bridge as B
    from mmhg.budget import Budget
    m = M.load_manifest(cfg["paths"]["manifest"])
    bud = Budget()
    n_steps = DRY["profile_steps"] if cfg["_dry"] else 100
    with guard(cfg):
        model = load_model(cfg)
        c = cfg["adapters"]["library"][0]
        bank = B.install_lora(model, [c["id"]], cfg["adapters"]["rank"], cfg["adapters"]["alpha"])
        B.train_candidate(model, bank, c["id"], c["family"], c["seed"], m["splits"]["T"],   # warm-up
                          cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], steps=3,
                          batch=cfg["adapters"]["batch"], lr=cfg["adapters"]["lr"], log_every=0)
        with bud.track("train_steps", n=n_steps, batch=cfg["adapters"]["batch"]):
            B.train_candidate(model, bank, c["id"], c["family"], c["seed"], m["splits"]["T"],
                              cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], steps=n_steps,
                              batch=cfg["adapters"]["batch"], lr=cfg["adapters"]["lr"], log_every=25)
        img, _ = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], m["splits"]["V"][0])
        B.predict(model, img)                                                                    # warm-up
        for _ in range(5):
            with bud.track("inference_1_image"):
                B.predict(model, img)
        inf_ov = None
        if ov_cfg(cfg):                 # optional step: time the larger vocabulary, never fatal for the main protocol
            try:
                B.set_vocabulary(model, ov_names(cfg))
                B.predict(model, img)                                                            # warm-up
                for _ in range(3):
                    with bud.track("inference_1_image_ov"):
                        B.predict(model, img)
                inf_ov = bud.records["inference_1_image_ov"]["seconds"] / 3
            except Exception as e:  # noqa: BLE001
                print(f"WARNING: timing with the larger vocabulary failed ({type(e).__name__}: {e}); "
                      "the open-vocabulary diagnostic has no estimate")
            finally:
                B.set_vocabulary(model, source_names(cfg))
        pre = _profile_prereg(cfg, model, bank, c["id"], img, m)
    r = bud.records
    step_s = r["train_steps"]["seconds"] / n_steps
    inf_s = r["inference_1_image"]["seconds"] / 5
    n_c = len(all_candidates(cfg))
    n_util = (len(m["splits"]["R"]) + len(m["splits"]["V"])) * (n_c + 1) * len(cfg["utilities"]["variants"])
    est = {"device": r["train_steps"]["device"], "sec_per_step": step_s, "sec_per_inference": inf_s,
           "peak_mem_mb_train": r["train_steps"]["peak_mem_mb"],
           "est_gpu_hours_adapters": step_s * int(cfg["adapters"]["steps"]) * n_c / 3600,
           "est_gpu_hours_utilities": inf_s * n_util / 3600 * 1.15,   # +15% loading/overhead
           "cap_gpu_hours": cfg["budget"]["gpu_hours_cap"],
           "note": "measured on this machine; base training on T and setup not included"}
    est["est_total"] = est["est_gpu_hours_adapters"] + est["est_gpu_hours_utilities"]
    # optional steps: reported apart, never added to est_total (the plan's protocol)
    reps, _ = extras_of(cfg)
    n_v, n_var = len(m["splits"]["V"]), len(cfg["utilities"]["variants"])
    est["est_gpu_hours_extras"] = (step_s * int(cfg["adapters"]["steps"]) * len(reps)
                                   + inf_s * n_v * (len(reps) + len(mixture_table(cfg))) * n_var * 1.15) / 3600
    est["sec_per_inference_ov"] = inf_ov
    if inf_ov is not None:
        o = ov_cfg(cfg)
        n_img = min(len(m["splits"][o["split"]]), int(o["max_images"] or 10 ** 9))
        n_cand = 1 + n_c + len(mixture_table(cfg, with_ov=True))
        est["est_gpu_hours_ov"] = inf_ov * (n_img * len(o["variants"]) + len(m["splits"]["P"])) * n_cand * 1.15 / 3600
    else:
        est["est_gpu_hours_ov"] = None
    est["prereg"] = _prereg_hours(cfg, m, pre, step_s, inf_s)
    bud.save(str(out_dir(cfg) / "profile_budget.json"))
    (out_dir(cfg) / "profile_estimate.json").write_text(json.dumps(est, indent=1))
    print(json.dumps(est, indent=1))
    h = est["prereg"]["hours"]
    print("\nStima delle ore GPU su questa macchina (misurata qui, esclusa la base su T e i caricamenti):")
    for k, v in h.items():
        print(f"  {k:<28} {v:6.2f} h")
    print(f"  {'totale':<28} {sum(h.values()):6.2f} h   (picco di memoria con J: {pre['peak_mem_mb_j'] or 'n.d.'} MB)")


def _profile_prereg(cfg, model, bank, cid, img, m):
    """Seconds of one exact-fp32 forward with readouts, of one readout backward (J), of one inference with the
    19-class vocabulary; on one V image, with the profile's adapter (its correction is not zero after 100 steps)."""
    import torch
    from mmhg import probes as P, regions as RG, s2corr_bridge as B
    _, lab = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], m["splits"]["V"][0])
    present = [int(x) for x in np.unique(lab) if x != 255]
    pairs = [(a, b) for a in present for b in present if a != b][:7] or [(0, 1)]
    R = cfg.get("regions") or {}
    regs = {}
    for c_, k_ in pairs:
        regs.setdefault(c_, RG.pair_regions(lab, c_, k_, int(R.get("width_px", 8)), int(R.get("min_px", 256))))
    dev = next(model.parameters()).device
    slots = P.make_slots(regs, pairs, RG.REGIONS, dev)[:21] or P.make_slots(
        {0: {"interior": np.ones_like(lab, bool), "boundary": np.zeros_like(lab, bool), "background": np.zeros_like(lab, bool)}},
        [(0, 1)], RG.REGIONS, dev)
    out = {"n_slots_timed": len(slots)}
    sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    with B.exact_fp32():
        B.exact_fp32_settle()
        cfgs = {f"a{i}": (cid, al, None) for i, al in enumerate((0.25, 0.5, 1.0))}
        P.measure_E(model, bank, img, [slots], {"w": (cid, 1.0, None)})              # warm-up
        sync(); t = time.perf_counter()
        P.measure_E(model, bank, img, [slots], cfgs)
        sync(); out["sec_forward_exact"] = (time.perf_counter() - t) / (1 + len(cfgs))
        dst = P.correction_stacks(bank, [cid])
        P.sensitivity_J(model, bank, img, slots[:1], dst)                              # warm-up
        sync(); t = time.perf_counter()
        P.sensitivity_J(model, bank, img, slots, dst)
        sync(); tj = time.perf_counter() - t
        out["sec_backward_per_readout"] = max(tj - out["sec_forward_exact"], 0.0) / len(slots)
    out["peak_mem_mb_j"] = round(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None
    try:
        with open(Path(cfg["paths"]["s2corr_repo"]) / cfg["vocabulary"]["full_json"]) as f:
            names19 = [str(n) for n in json.load(f)]
        B.set_vocabulary(model, names19)
        B.predict(model, img)                                                            # warm-up
        sync(); t = time.perf_counter()
        for _ in range(3):
            B.predict(model, img)
        sync(); out["sec_inference_19"] = (time.perf_counter() - t) / 3
    finally:
        B.set_vocabulary(model, source_names(cfg))
    return out


def _prereg_hours(cfg, m, pre, step_s, inf_s):
    """GPU-hour estimate of every stage of the preregistration from the measured unit costs."""
    nR, nV = len(m["splits"]["R"]), len(m["splits"]["V"])
    nvar = len(cfg["utilities"]["variants"])
    lib = lib_entries(cfg, ("library",))
    allad = lib_entries(cfg)
    dev = dev_entries(cfg)
    fwd, bwd = pre["sec_forward_exact"], pre["sec_backward_per_readout"]
    S = 21                                                     # readouts per probe at most: 7 pairs x 3 regions
    P_ = cfg["pilot"]
    pil = int(P_["n_probes"]) * (fwd * (2 + len(P_["alphas"])) + fwd + S * bwd) + int(P_["fd_images"]) * 2 * fwd
    n_probes = int(cfg["manifest"]["n_probes"])
    sig = n_probes * (fwd * (1 + len(allad) * len(cfg["signatures"]["alphas"])) + fwd + S * bwd)
    bt = cfg.get("block_test") or {}
    nver = int((cfg.get("verification") or {}).get("expected_images", 500))
    hours = {
        "pilota (adattatore + misure)": (step_s * int(cfg["adapters"]["steps"]) + pil) / 3600,
        "margine (3 adattatori + utilità)": (step_s * int(cfg["adapters"]["steps"]) * (len(lib) - 1)
                                             + inf_s * (nR + nV) * nvar * (1 + len(lib)) * 1.15) / 3600,
        "completo: adattatori": step_s * int(cfg["adapters"]["steps"]) * (len(allad) - len(lib)) / 3600,
        "completo: firme (con J)": sig / 3600,
        "completo: utilità e centroidi": (inf_s * (nR + nV) * nvar * (1 + len(dev) - len(lib)) * 1.15
                                          + inf_s * len(allad) * int(cfg["selector"].get("centroid_images", 64))) / 3600,
        "completo: test per blocco": len(dev) * int(bt.get("cases_per_adapter", 4)) * (4 * fwd + bwd) / 3600,
        "verifica (7 e 19 classi)": nver * (1 + len(allad)) * (inf_s + pre["sec_inference_19"]) * 1.15 / 3600,
    }
    return {"unit_costs": pre, "hours": hours,
            "note": "stima da costi unitari misurati su questa macchina; J calcolata in tutti i casi (limite superiore)"}


def _check_reuse(meta_saved: dict, meta_now: dict) -> list:
    keys = ["family", "seed", "steps", "batch", "lr", "sampler_seed", "rank", "alpha", "manifest_hash", "base_sha256",
            "seeded_init"]
    return [k for k in keys if meta_saved.get(k, False if k == "seeded_init" else None) != meta_now.get(k)]


def _train_list(cfg, a, cands, done_key, reinit=False):
    """Train (or reuse from disk) the candidates in `cands`, same budget and image order for all.
    reinit=True gives each candidate a seeded init of its own (seed replicas)."""
    from mmhg import s2corr_bridge as B
    from mmhg.budget import Budget
    m = M.load_manifest(cfg["paths"]["manifest"])
    od = out_dir(cfg) / "adapters"; od.mkdir(exist_ok=True)
    bud = Budget()
    index_path = od / "index.json"
    index = json.loads(index_path.read_text()) if index_path.exists() else {}
    base_meta = common_meta(cfg, m)
    A = cfg["adapters"]
    with guard(cfg):
        model = load_model(cfg)
        L = logits_fn(model)
        probe_img = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], m["splits"]["V"][0])[0]
        bank = B.install_lora(model, [c["id"] for c in cands], A["rank"], A["alpha"])
        ref = L(probe_img)
        for c in cands:
            p = od / f"{c['id']}.pt"
            meta_now = {**base_meta, **c, "steps": steps_of(cfg), "batch": A["batch"], "lr": A["lr"],
                        "sampler_seed": A["sampler_seed"], "seeded_init": bool(reinit)}
            if p.exists() and not a.force:
                import torch
                saved = torch.load(str(p), map_location="cpu")["meta"]
                diff = _check_reuse(saved, meta_now)
                if diff:
                    sys.exit(f"{p} exists but was trained with different {diff}; use --force to retrain")
                index[c["id"]] = {**index.get(c["id"], {}), "path": str(p), "hash": bank.load_candidate(c["id"], str(p)),
                                  "reused": True}
                print(f"[{c['id']}] reused {p}")
                continue
            if reinit:
                bank.reinit(c["id"], int(c["seed"]))
            t0 = time.time()
            with bud.track(f"train_{c['id']}"):
                losses = B.train_candidate(model, bank, c["id"], c["family"], c["seed"], m["splits"]["T"],
                                           cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"],
                                           steps=steps_of(cfg), batch=A["batch"], lr=A["lr"],
                                           sampler_seed=A["sampler_seed"])
            h = bank.save_candidate(c["id"], str(p), meta=meta_now)
            index[c["id"]] = {"path": str(p), "hash": h, "final_loss_mean50": float(np.mean(losses[-50:])),
                              "first_loss_mean50": float(np.mean(losses[:50])), "n_params": bank.n_params(c["id"]),
                              "seconds": time.time() - t0}
            np.save(od / f"{c['id']}_losses.npy", np.array(losses))
            index_path.write_text(json.dumps(index, indent=1))       # checkpoint progress after each candidate
            bud.save(str(od / f"budget{'' if done_key == '_noop_unchanged_after_training' else '_extras'}.json"))
        bank.activate(None)
        after = L(probe_img)
        index[done_key] = bool((after - ref).abs().max() <= 1e-5)
    index_path.write_text(json.dumps(index, indent=1))
    bud.save(str(od / f"budget{'' if done_key == '_noop_unchanged_after_training' else '_extras'}.json"))
    print(json.dumps(index, indent=1))
    if not index[done_key]:
        sys.exit("base output changed after adapter training: shared-base assumption violated")


def cmd_train_adapters(cfg, a):
    cands = all_candidates(cfg)
    if a.only:
        want = [x.strip() for x in a.only.split(",") if x.strip()]
        unknown = [w for w in want if w not in {c["id"] for c in cands}]
        if unknown:
            sys.exit(f"--only: {unknown} not in adapters.library/baselines")
        cands = [c for c in cands if c["id"] in want]
    _train_list(cfg, a, cands, "_noop_unchanged_after_training", reinit=bool(cfg["adapters"].get("seeded_init", False)))


def cmd_train_extras(cfg, a):
    """Seed replicas (`extras.replicas`): same family as a library member, different seed."""
    reps, _ = extras_of(cfg)
    if not reps:
        print("no replica configured under extras.replicas: nothing to train")
        return
    clash = {c["id"] for c in reps} & {c["id"] for c in all_candidates(cfg)}
    if clash:
        sys.exit(f"replica ids already used by library/baseline candidates: {sorted(clash)}")
    _train_list(cfg, a, reps, "_noop_unchanged_after_extras", reinit=True)


def _probe_batches(cfg, m, size=512, bs=8):
    import torch
    from PIL import Image
    from mmhg import s2corr_bridge as B
    probes = m["splits"]["P"][:DRY["probes"]] if cfg["_dry"] else m["splits"]["P"]
    xs = []
    for iid in probes:          # fixed order from the manifest
        img, _ = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)
        H, W = img.shape[:2]; s = min(H, W)
        crop = img[(H - s) // 2:(H - s) // 2 + s, (W - s) // 2:(W - s) // 2 + s]
        crop = np.asarray(Image.fromarray(crop).resize((size, size), Image.BILINEAR))
        xs.append(torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1))).float())
    X = torch.stack(xs)
    return [X[i:i + bs] for i in range(0, len(X), bs)]


def cmd_build_signatures(cfg, a):
    from mmhg import s2corr_bridge as B
    from mmhg import probes as P
    m = M.load_manifest(cfg["paths"]["manifest"])
    od = out_dir(cfg) / "adapters"
    idx = json.loads((od / "index.json").read_text())
    cands = [c["id"] for c in all_candidates(cfg)]
    with guard(cfg):
        model = load_model(cfg)
        bank = B.install_lora(model, cands, cfg["adapters"]["rank"], cfg["adapters"]["alpha"])
        for c in cands:
            assert bank.load_candidate(c, idx[c]["path"]) == idx[c]["hash"], f"hash mismatch {c}"
        names = source_names(cfg)
        ext = B.make_extractor(model, B.fixed_text_embeddings(model, names))
        batches = _probe_batches(cfg, m)
        sigs = {c: P.build_signature(ext, bank.activate, c, batches) for c in cands}
        wstats = {c: bank.weight_stats(c).numpy().tolist() for c in cands}
    P.save_signatures(str(out_dir(cfg) / "signatures.npz"), sigs, {
        **common_meta(cfg, m), "candidate_hashes": {c: idx[c]["hash"] for c in cands},
        "n_probes": sum(len(b) for b in batches), "weight_stats_B6": wstats})
    print({c: s["signature"].shape for c, s in sigs.items()})


def _variant_image(iid, img, lab, variant, seed):
    if variant == "clean":
        return img, lab
    fam = variant.split(":", 1)[1]
    if fam == "mixed":
        fam = TF.mixed_family(iid)
    if fam in TF.RESERVE_FAMILIES:
        raise ValueError("reserve families are for E2 only")
    rng = np.random.default_rng(TF.shifted_variant_seed(iid, fam, seed))
    im2, lb2, _ = TF.transform(fam, img, lab, rng, "shift")
    return im2, lb2


def _keep(x):
    return x


class EvalImages:
    """Map-style dataset of (image_id, group, img, lab) for one split/variant (DataLoader workers)."""

    def __init__(self, ids, cs_root, lab_root, variant, seed, lut=None):
        self.ids, self.cs_root, self.lab_root, self.variant, self.seed = list(ids), cs_root, lab_root, variant, seed
        self.lut = lut          # None: CS-7 labels (0..6); else trainId -> index of a larger test vocabulary

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from mmhg import s2corr_bridge as B
        iid = self.ids[i]
        if self.lut is None:
            img, lab = B.load_pair(self.cs_root, self.lab_root, iid)
        else:
            img, lab = B.load_pair_vocab(self.cs_root, iid, self.lut)
        img, lab = _variant_image(iid, img, lab, self.variant, self.seed)
        return iid, M.sequence_of(iid), img, lab


def _collect_tables(cfg, a, prefix, class_names, install, cand_roles, cand_hashes, splits, variants, ids_of,
                    mixtures=None, vocabulary=None, meta=None, budget_file="utilities_budget.json", after=None):
    """Run `cand_roles` on the images of every (split, variant) and store per-image confusion matrices.
    Resumable: (split, variant) blocks already complete on disk are skipped."""
    import torch
    from mmhg import s2corr_bridge as B
    from mmhg.utility import UtilityTable, collect
    from mmhg.budget import Budget
    m = M.load_manifest(cfg["paths"]["manifest"])
    od = out_dir(cfg); idx = json.loads((od / "adapters" / "index.json").read_text())
    if os.path.exists(prefix + ".csv") and not a.force:
        table = UtilityTable.load(prefix)
        saved = json.loads(Path(prefix + "_meta.json").read_text()).get("candidate_hashes")
        if saved != cand_hashes:
            sys.exit(f"{prefix}: existing rows were computed with different adapters; use --force to recompute")
        print(f"resuming {Path(prefix).name}: {len(table.rows)} rows already on disk")
    else:
        table = UtilityTable(num_classes=len(class_names))
    bud = Budget()
    with guard(cfg):
        model = load_model(cfg)
        if vocabulary is not None:
            B.set_vocabulary(model, vocabulary)
        bank = B.install_lora(model, install, cfg["adapters"]["rank"], cfg["adapters"]["alpha"])
        for c in install:
            assert bank.load_candidate(c, idx[c]["path"]) == idx[c]["hash"], f"hash mismatch {c}"
        for name, weights in (mixtures or {}).items():
            bank.define_mixture(name, weights)

        def predict(cid, img):
            bank.activate(cid)
            return B.predict(model, img)

        lut = B.trainid_lut(class_names) if vocabulary is not None else None
        nw = n_workers()
        for split in splits:
            for variant in variants:
                ids = ids_of(split)
                if table.is_complete(split, variant, ids, [c for c, _ in cand_roles]):
                    print(f"{split} {variant}: already complete, skipped")
                    continue
                table.drop(split, variant)
                ds = EvalImages(ids, cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"],
                                variant, cfg["utilities"]["shift_seed"], lut=lut)
                # collate_fn=_keep: with batch_size=None the default would turn numpy arrays into tensors
                dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=nw,
                                                 collate_fn=_keep, **({"prefetch_factor": 2} if nw > 0 else {}))
                t0 = time.time()
                with bud.track(f"utilities_{split}_{variant}"):
                    rid = collect(table, dl, cand_roles, predict, split, variant)
                print(f"{split} {variant} {rid}: {len(ds)} images x {len(cand_roles)} candidates in {time.time() - t0:.0f}s", flush=True)
                table.save(prefix, meta={**common_meta(cfg, m), "candidate_hashes": cand_hashes, **(meta or {})})
        if after is not None:
            with bud.track("after"):
                after(model, bank, predict, m)
        bank.activate(None)
    if bud.records:                     # a resumed call that collected nothing must not erase the recorded timings
        bud.save(str(od / budget_file))


def _trained_index(cfg, ids):
    idx_path = out_dir(cfg) / "adapters" / "index.json"
    idx = json.loads(idx_path.read_text()) if idx_path.exists() else {}
    missing = [c for c in ids if c not in idx]
    if missing:
        sys.exit(f"adapters not trained yet: {missing} (run train_adapters / train_extras first)")
    return idx


def _e1_rule(cfg, record: bool):
    """The noise-gate setting is fixed BEFORE the utilities are collected: recorded once, then read back."""
    p = out_dir(cfg) / "e1_rule.json"
    now = bool(cfg["e1"].get("noise_gate", False))
    if p.exists():
        rule = json.loads(p.read_text())
        if bool(rule["noise_gate"]) != now:
            print(f"WARNING: e1.noise_gate is now {now}, but {rule['noise_gate']} was recorded on {rule['fixed_at']}: "
                  "the recorded value is used")
        return bool(rule["noise_gate"])
    if record:
        p.write_text(json.dumps({"noise_gate": now, "fixed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "config": cfg["_path"]}, indent=1))
    return now


def cmd_collect_utilities(cfg, a):
    _e1_rule(cfg, record=True)
    m = M.load_manifest(cfg["paths"]["manifest"])
    lib = [c["id"] for c in cfg["adapters"]["library"]]
    base = [c["id"] for c in cfg["adapters"].get("baselines", [])]
    idx = _trained_index(cfg, lib + base)
    cand_roles = [("0", "library")] + [(c, "library") for c in lib] + [(c, "baseline") for c in base]
    _collect_tables(cfg, a, str(out_dir(cfg) / "utilities"), source_names(cfg), lib + base, cand_roles,
                    {c: idx[c]["hash"] for c in lib + base}, ("R", "V"), cfg["utilities"]["variants"],
                    lambda split: split_ids(cfg, m, split))


def cmd_collect_extras(cfg, a):
    """Seed replicas and mixtures (uniform fusion, interpolation: B2 of the plan) on V, 7-class vocabulary."""
    from mmhg.adapters import mixture_hash
    m = M.load_manifest(cfg["paths"]["manifest"])
    reps = [c["id"] for c in extras_of(cfg)[0]]
    mix = mixture_table(cfg)
    if not reps and not mix:
        print("no replica or mixture configured under extras: nothing to collect")
        return
    main = [c["id"] for c in all_candidates(cfg)]
    idx = _trained_index(cfg, main + reps)
    comp = {c: idx[c]["hash"] for c in main + reps}
    for name, w in mix.items():
        unknown = [c for c in w if c not in comp]
        if unknown or name in comp or name == "0":
            sys.exit(f"mixture {name!r}: unknown components {unknown} or name already used")
    hashes = {**{c: comp[c] for c in reps}, **{n: mixture_hash(w, comp) for n, w in mix.items()}}
    cand_roles = [(c, "replica") for c in reps] + [(n, "mixture") for n in mix]
    _collect_tables(cfg, a, str(out_dir(cfg) / "utilities_extra"), source_names(cfg), main + reps, cand_roles, hashes,
                    ("V",), cfg["utilities"]["variants"], lambda split: split_ids(cfg, m, split), mixtures=mix,
                    meta={"mixtures": mix, "replicas": reps}, budget_file="utilities_extra_budget.json")


def cmd_collect_ov(cfg, a):
    """Open-vocabulary diagnostic on SOURCE images: every candidate with a larger test vocabulary.
    Labels of the never-supervised classes are read only to measure (see mmhg/ovdiag.py)."""
    from mmhg import s2corr_bridge as B
    from mmhg.adapters import mixture_hash
    o = ov_cfg(cfg)
    if not o:
        print("no ov_diagnostic section in the config: nothing to do")
        return
    m = M.load_manifest(cfg["paths"]["manifest"])
    names = ov_names(cfg)
    seen = source_names(cfg)
    if any(n not in names for n in seen):
        sys.exit("the larger vocabulary must contain every source class name")
    lib = [c["id"] for c in cfg["adapters"]["library"]]
    base = [c["id"] for c in cfg["adapters"].get("baselines", [])]
    idx = _trained_index(cfg, lib + base)
    comp = {c: idx[c]["hash"] for c in lib + base}
    mix = {n: w for n, w in mixture_table(cfg, with_ov=True).items() if all(c in comp for c in w)}
    hashes = {**comp, **{n: mixture_hash(w, comp) for n, w in mix.items()}}
    cand_roles = ([("0", "library")] + [(c, "library") for c in lib] + [(c, "baseline") for c in base]
                  + [(n, "mixture") for n in mix])
    cands = [c for c, _ in cand_roles]
    od = out_dir(cfg)
    ids = ov_ids(cfg, m)
    probes = m["splits"]["P"][:DRY["probes"]] if cfg["_dry"] else m["splits"]["P"]

    def after(model, bank, predict, m_):
        # text embeddings of the vocabulary (label-free predictor 1)
        emb = B.fixed_text_embeddings(model, names).float().cpu().numpy()
        np.savez_compressed(od / "ov_text.npz", names=np.array(names), emb=emb)
        # prediction histograms on the probe images, no labels involved (label-free predictor 2)
        hp = od / "ov_probe_hist.npz"
        if hp.exists() and not a.force:
            z = np.load(hp, allow_pickle=False)
            if list(z["candidates"]) == cands and list(z["probe_ids"]) == list(probes) and str(z["hashes"]) == json.dumps(hashes, sort_keys=True):
                print("probe histograms already on disk, skipped")
                return
        hist = np.zeros((len(probes), len(cands), len(names)), np.int64)
        for i, iid in enumerate(probes):
            img = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)[0]
            for j, c in enumerate(cands):
                hist[i, j] = np.bincount(predict(c, img).ravel(), minlength=len(names))[:len(names)]
        np.savez_compressed(hp, hist=hist, candidates=np.array(cands), probe_ids=np.array(list(probes)),
                            hashes=np.array(json.dumps(hashes, sort_keys=True)))
        print(f"probe histograms: {len(probes)} probes x {len(cands)} candidates")

    _collect_tables(cfg, a, str(od / "utilities_ov"), names, lib + base, cand_roles, hashes, (o["split"],), o["variants"],
                    lambda split: ids, mixtures=mix, vocabulary=names,
                    meta={"class_names": names, "seen_names": seen, "mixtures": mix, "split": o["split"],
                          "variants": o["variants"], "n_images": len(ids), "max_images": o["max_images"]},
                    budget_file="utilities_ov_budget.json", after=after)


def cmd_ov_report(cfg, a):
    from mmhg import ovdiag
    from mmhg.utility import UtilityTable
    od = out_dir(cfg)
    if not (od / "utilities_ov.csv").exists():
        sys.exit("no open-vocabulary table yet: run collect_ov first")
    t = UtilityTable.load(str(od / "utilities_ov"))
    meta = json.loads((od / "utilities_ov_meta.json").read_text())
    text = np.load(od / "ov_text.npz")["emb"] if (od / "ov_text.npz").exists() else None
    ph = None
    if (od / "ov_probe_hist.npz").exists():
        z = np.load(od / "ov_probe_hist.npz", allow_pickle=False)
        ph = {"hist": z["hist"], "candidates": [str(c) for c in z["candidates"]]}
    for v in meta["variants"]:
        res = ovdiag.analyse(t, meta["split"], v, meta["class_names"], meta["seen_names"], text_emb=text, probe_hist=ph,
                             mixtures=meta.get("mixtures"), n_boot=200 if cfg["_dry"] else cfg["e1"]["bootstrap"])
        ovdiag.write(res, str(od / f"ov_report_{v.replace(':', '_')}"), banner=banner(cfg))
        base = res["per_candidate"]["0"]
        print(v, f"base: seen {base['miou_seen']:.2f} novel {base['miou_novel']:.2f}")


def cmd_e1_report(cfg, a):
    from mmhg import e1
    from mmhg.utility import UtilityTable
    od = out_dir(cfg)
    t = UtilityTable.load(str(od / "utilities"))
    e = cfg["e1"]
    names = source_names(cfg)
    nb = 200 if cfg["_dry"] else e["bootstrap"]
    extra = UtilityTable.load(str(od / "utilities_extra")) if (od / "utilities_extra.csv").exists() else None
    fams = {c["id"]: c["family"] for c in all_candidates(cfg) + extras_of(cfg)[0]}
    for v in cfg["utilities"]["variants"]:
        # condition of each image, when the variant has one that is known by construction
        cond = ({r["image_id"]: TF.mixed_family(r["image_id"]) for r in t.rows if r["variant"] == v}
                if v == "shift:mixed" else None)
        res = e1.analyse(t, v, help_eps=e["help_eps_pts"], go=e["go_pts"], stop=e["stop_pts"], n_boot=nb,
                         class_names=names, conditions=cond, noise_gate=_e1_rule(cfg, record=False))
        if extra is not None:
            try:
                res["extras"] = e1.analyse_extras(t, extra, v, fams, n_boot=nb, class_names=names)
            except (ValueError, AssertionError) as err:
                res["extras"] = {"error": str(err)}
                print(f"extras not reported for {v}: {err}")
        e1.write(res, str(od / f"e1_{v.replace(':', '_')}"), synthetic=False, banner=banner(cfg))
        print(v, res["decision"], f"margin {res['margin_pts']:.2f}", "(dry run, not a result)" if cfg["_dry"] else "")


def cmd_class_gate(cfg, a):
    """Do per-class gains repeat? Exploratory check added on 2026-12-09, after the margin check's STOP; it is NOT
    part of the preregistration and decides nothing in it.

    The margin check found that per-image preferences among the candidates are noise. A choice per class sums
    hundreds of images instead. On V, for each evaluation variant, the images are split at random into two halves
    (many times); each candidate's IoU per class is computed on each half from the stored confusion matrices, and
    the gains over the base are compared between the halves. Reported: their correlation, how often a class's
    best candidate is the same in both halves against chance, and the per-class gains on the whole of V.
    The per-class best IoUs come from different candidates, so their mean is an optimistic ceiling, not a
    segmentation that one model produces; its transferred value (classes assigned on one half, scored on the other)
    is reported against the best fixed candidate chosen the same way."""
    from mmhg.evaluation import iou_from_conf
    from mmhg.utility import UtilityTable
    od = out_dir(cfg)
    t = UtilityTable.load(str(od / "utilities"))
    names = source_names(cfg)
    n_split = 100 if cfg["_dry"] else 1000
    pct = lambda x: (float(np.nanmean(x)), float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))
    res, L = {"note": "exploratory, outside the preregistration", "n_splits": n_split, "variants": {}}, []
    L.append("Scelta per classe: i guadagni per classe si ripetono fra due metà di V? "
             "(controllo esplorativo, fuori dalla preregistrazione)")
    for v in cfg["utilities"]["variants"]:
        imgs, _, cands, _, CM = t.matrix("V", v)
        if cands[0] != "0":
            raise ValueError(f"the base (candidate 0) is missing from the utilities of {v}")
        n, J, C = len(imgs), len(cands), CM.shape[-1]
        rng = np.random.default_rng(0)

        def ious(rows):
            tot = CM[rows].sum(0)                                        # [J, C, C]
            return 100.0 * np.stack([iou_from_conf(tot[j]) for j in range(J)])   # [J, C], IoU points

        full = ious(np.arange(n))
        r_s, agree, chance, ceil_t = [], [], [], []
        for _ in range(n_split):
            perm = rng.permutation(n)
            i1, i2 = ious(perm[: n // 2]), ious(perm[n // 2:])
            g1, g2 = (i1[1:] - i1[0]).ravel(), (i2[1:] - i2[0]).ravel()
            ok = np.isfinite(g1) & np.isfinite(g2)
            if ok.sum() >= 3 and g1[ok].std() > 0 and g2[ok].std() > 0:
                r_s.append(float(np.corrcoef(g1[ok], g2[ok])[0, 1]))
            cls = [c for c in range(C) if np.isfinite(i1[:, c]).all() and np.isfinite(i2[:, c]).all()]
            if not cls:
                continue
            b1 = np.array([int(np.argmax(i1[:, c])) for c in cls])
            b2 = np.array([int(np.argmax(i2[:, c])) for c in cls])
            agree.append(float(np.mean(b1 == b2)))
            chance.append(float(np.sum(np.bincount(b1, minlength=J) * np.bincount(b2, minlength=J))) / len(cls) ** 2)
            fixed = int(np.argmax(i1[:, cls].mean(1)))                   # best fixed candidate on the first half
            ceil_t.append(float(np.mean([i2[b, c] for b, c in zip(b1, cls)]) - i2[fixed, cls].mean()))
        r_m, a_m, c_m, t_m = pct(r_s), pct(agree), float(np.mean(chance)), pct(ceil_t)
        gains = full[1:] - full[0]
        res["variants"][v] = {"n_images": n, "candidates": cands, "classes": names[:C],
                              "gain_correlation_between_halves": r_m, "same_best_per_class": a_m,
                              "same_best_by_chance": c_m, "transferred_optimistic_ceiling_pts": t_m,
                              "iou_full_V": full.tolist()}
        L.append(f"variante {v}, V: {n} immagini, {C} classi, {J - 1} adattatori, {n_split} divisioni in due metà")
        L.append(f"  correlazione dei guadagni sulla base fra le due metà: {r_m[0]:.2f} (95%: {r_m[1]:.2f} … {r_m[2]:.2f})")
        L.append(f"  stesso candidato migliore per classe nelle due metà: {a_m[0]:.2f} (atteso per caso {c_m:.2f})")
        L.append(f"  tetto ottimistico per classe meno il miglior fisso, sull'altra metà: {t_m[0]:+.2f} punti "
                 f"(95%: {t_m[1]:+.2f} … {t_m[2]:+.2f})")
        L.append("  guadagni per classe su tutta V (punti di IoU sulla base):")
        w = max(len(s) for s in names[:C])
        L.append("    " + " " * w + "".join(f"{c:>10}" for c in cands[1:]))
        for c in range(C):
            L.append(f"    {names[c]:<{w}}" + "".join(f"{gains[j, c]:>+10.2f}" for j in range(J - 1)))
    _write_json(od / "class_gate.json", res)
    (od / "class_gate.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"class gate: {od / 'class_gate.md'}" + (" (dry run, not a result)" if cfg["_dry"] else ""))


def _c19_names(cfg):
    """The 19-class vocabulary and the indices of the 7 seen classes in it."""
    with open(Path(cfg["paths"]["s2corr_repo"]) / cfg["vocabulary"]["full_json"]) as f:
        names19 = [str(n) for n in json.load(f)]
    seen = source_names(cfg)
    if any(n not in names19 for n in seen):
        sys.exit("the 19-class vocabulary must contain every source class name")
    return names19, [names19.index(n) for n in seen]


def _c19_setup(cfg):
    """Candidates of the exploratory 19-class study: the base, the margin's four adapters, the same at strength 2."""
    from mmhg.adapters import mixture_hash
    lib = [c["id"] for c in cfg["adapters"]["library"]]
    idx = _trained_index(cfg, lib)
    comp = {c: idx[c]["hash"] for c in lib}
    mix = {f"{c}@2": {c: 2.0} for c in lib}
    hashes = {**comp, **{n: mixture_hash(w, comp) for n, w in mix.items()}}
    return ["0"] + lib + list(mix), lib, mix, hashes


def _c19_collect(cfg, path, split, variant, ids, cands, bank, model, lut, C, hashes, router=None, assign_hash=None,
                 save_every=20, activate=None, extra=None):
    """Per image: every candidate's 19-class confusion matrix and label-free class statistics; with a router, also
    the confusion matrix of each routed segmentation; with `extra` ({column: setup()}), one more forward pass per
    column after setup(). activate(c) puts candidate c in place (default: the adapter bank). Resumable per image."""
    import torch
    from mmhg import classes19 as K, s2corr_bridge as B
    activate = activate or bank.activate
    extra = extra or {}
    cols = list(cands) + (router.columns if router is not None else []) + list(extra)
    blk = K.Block(path, cols, len(cands), C, {"hashes": hashes, "assign_hash": assign_hash, "split": split,
                                              "variant": variant, "vocabulary_size": C})
    todo = [i for i in ids if not blk.has(i)]
    tag = f"[19 classi {split} {variant}]"
    if not todo:
        print(f"{tag} già completo ({len(ids)} immagini)")
        return blk
    ds = EvalImages(todo, cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], variant,
                    cfg["utilities"]["shift_seed"], lut=lut)
    nw = n_workers()
    dl = torch.utils.data.DataLoader(ds, batch_size=None, shuffle=False, num_workers=nw, collate_fn=_keep,
                                     **({"prefetch_factor": 2} if nw > 0 else {}))
    dev = next(model.parameters()).device
    t0 = time.time()
    for n, (iid, grp, img, lab) in enumerate(dl):
        labt = torch.from_numpy(np.ascontiguousarray(lab)).to(dev)
        cms = np.zeros((len(cols), C, C), np.int64)
        st = np.zeros((len(cands), len(K.STATS), C))
        if router is not None:
            router.start()
        for j, c in enumerate(cands):
            activate(c)
            p = B.scores(model, img)
            pred = p.argmax(0)
            cms[j] = K.confusion_t(pred, labt, C)
            st[j] = K.class_stats(p, pred)
            if router is not None:
                router.feed(c, p, pred)
            del p, pred
        activate(None)
        k0 = len(cands)
        if router is not None:
            pr = router.preds()
            for k, name in enumerate(router.columns):
                cms[k0 + k] = K.confusion_t(pr[name], labt, C)
            router.start()
            k0 += len(router.columns)
        for k, (name, setup) in enumerate(extra.items()):
            setup()
            cms[k0 + k] = K.confusion_t(B.scores(model, img).argmax(0), labt, C)
        if extra:
            activate(None)
        blk.add(iid, grp, cms, st)
        if (n + 1) % save_every == 0:
            blk.save()
            print(f"{tag} {len(ids) - len(todo) + n + 1}/{len(ids)} immagini ({time.time() - t0:.0f}s)", flush=True)
    blk.save()
    print(f"{tag} {len(ids)}/{len(ids)} immagini ({time.time() - t0:.0f}s)", flush=True)
    return blk


def cmd_classes19(cfg, a):
    """Exploratory, outside the preregistration (2026-12-09): per-class gains on 19 classes and per-class routing.
    Order: text embeddings and label-free statistics on the probes P; R (both variants); assignments chosen on R
    and written to files; only then V (both variants), with the routed segmentations. See mmhg/classes19.py."""
    from mmhg import classes19 as K, s2corr_bridge as B
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = _c19_names(cfg)
    C = len(names19)
    cands, lib, mix, hashes = _c19_setup(cfg)
    od = _pdir(cfg, "explore_classes19")
    variants = list(cfg["utilities"]["variants"])
    lut = B.trainid_lut(names19)
    tagv = lambda v: v.replace(":", "_")                                 # noqa: E731
    with guard(cfg):
        model = load_model(cfg)
        bank, _ = _load_bank(cfg, model, lib)
        for name, w in mix.items():
            bank.define_mixture(name, w)
        B.set_vocabulary(model, names19)
        try:
            bank.activate(None)
            emb = B.fixed_text_embeddings(model, names19).float().cpu().numpy()
            np.savez_compressed(od / "text19.npz", names=np.array(names19), emb=emb)
            pp = od / "probe_stats19.npz"
            probes = _probe_ids(cfg, m)
            ok = False
            if pp.exists():
                z = np.load(pp, allow_pickle=False)
                ok = (list(z["cands"]) == cands and list(z["probe_ids"]) == list(probes)
                      and str(z["hashes"]) == json.dumps(hashes, sort_keys=True))
            if not ok:
                ps = np.zeros((len(probes), len(cands), len(K.STATS), C))
                for i, iid in enumerate(probes):
                    img = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)[0]
                    for j, c in enumerate(cands):
                        bank.activate(c)
                        ps[i, j] = K.class_stats(B.scores(model, img))
                    bank.activate(None)
                np.savez_compressed(pp, stats=ps, cands=np.array(cands), probe_ids=np.array(list(probes)),
                                    hashes=np.array(json.dumps(hashes, sort_keys=True)))
                print(f"[19 classi P] statistiche senza etichette su {len(probes)} sonde")
            Rids = split_ids(cfg, m, "R")
            for v in variants:
                _c19_collect(cfg, od / f"R_{tagv(v)}", "R", v, Rids, cands, bank, model, lut, C, hashes)
            for v in variants:                     # frozen BEFORE any image of V is read
                ap = od / f"assign_{tagv(v)}.json"
                if ap.exists():
                    old = json.loads(ap.read_text())
                    if old["hashes"] != hashes or old["candidates"] != cands:
                        sys.exit(f"{ap}: fixed with other adapters; delete the explore_classes19 folder to start over")
                    continue
                R = K.Block(od / f"R_{tagv(v)}", cands, len(cands), C,
                            {"hashes": hashes, "assign_hash": None, "split": "R", "variant": v,
                             "vocabulary_size": C}).arrays(Rids)
                asg = K.choose_assignments(R["cms"], R["stats"], cands, seen, emb)
                _write_json(ap, {**asg, "variant": v, "hashes": hashes, "n_images_R": len(Rids), "classes": names19,
                                 "fixed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "note": "chosen on R before any image of V was read"})
                print(f"[19 classi] scelte per classe fissate su R per {v}: {ap.name}")
            Vids = split_ids(cfg, m, "V")
            for v in variants:
                asg = json.loads((od / f"assign_{tagv(v)}.json").read_text())
                routes = {k: r for k, r in asg["routes"].items() if r is not None}
                _c19_collect(cfg, od / f"V_{tagv(v)}", "V", v, Vids, cands, bank, model, lut, C, hashes,
                             router=K.Router(routes), assign_hash=_sha_json(routes))
        finally:
            bank.activate(None)
            B.set_vocabulary(model, source_names(cfg))


def _text_reference_state(cfg):
    """Text-tower parameters of the pre-trained CLIP: the same model built without the base weights."""
    from mmhg import s2corr_bridge as B
    ref, _ = B.build_model(cfg["paths"]["s2corr_repo"], cfg["base"]["config"], "", model_opts(cfg),
                           device=cfg["base"].get("device", "cuda"))
    st = {n: p.detach().cpu().clone() for n, p in B.predictor_of(ref).clip_model.named_parameters()
          if n.startswith("text.")}
    del ref
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass
    return st


def cmd_classes19_text(cfg, a):
    """Exploratory, outside the preregistration (2026-12-09): per-class choice of the text encoder's fine-tuning
    strength on 19 classes; image side always the base. Order as classes19: P, R, assignments frozen, then V.
    See mmhg/textside.py."""
    import torch
    from mmhg import classes19 as K, s2corr_bridge as B, textside as T
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = _c19_names(cfg)
    C = len(names19)
    cands = T.experts()
    od = _pdir(cfg, "explore_text19")
    variants = list(cfg["utilities"]["variants"])
    lut = B.trainid_lut(names19)
    tagv = lambda v: v.replace(":", "_")                                 # noqa: E731
    with guard(cfg):
        ref = _text_reference_state(cfg)
        model = load_model(cfg)
        B.set_vocabulary(model, names19)
        ti = T.TextInterp(model, ref)
        diag = ti.diagnostics()
        _write_json(od / "text_diagnostics.json", diag)
        print(f"[testo] parametri interpolati {diag['n_interpolated']} su {diag['n_text_params']}, "
              f"cambiamento relativo mediano {diag['median_relative_change']:.4f}")
        if not ti.names:
            sys.exit("the base's text encoder equals the pre-trained one: nothing to interpolate")
        E = {T.expert_id(l): ti.embeds(names19, l) for l in T.LAMBDAS}
        ti.reset()
        own = B.predictor_of(model).get_text_embeds(names19, B.predictor_of(model).prompt_templates,
                                                    B.predictor_of(model).clip_model, None, cache_key="__mmhg_check")
        B.predictor_of(model).cache.pop("__mmhg_check", None)
        dmax = float((own.float() - E["0"].float()).abs().max())
        if dmax > 1e-5:
            sys.exit(f"text embeddings at λ = 1 differ from the base's own (max {dmax:.2e}): interpolation code is wrong")
        hashes = {"text": ti.fingerprint(), "lambdas": list(T.LAMBDAS)}

        def activate(c):
            if c is None:
                ti.reset()
            else:
                ti.inject(E[str(c)])

        try:
            emb = B.fixed_text_embeddings(model, names19).float().cpu().numpy()
            pp = od / "probe_stats19.npz"
            probes = _probe_ids(cfg, m)
            ok = False
            if pp.exists():
                z = np.load(pp, allow_pickle=False)
                ok = (list(z["cands"]) == cands and list(z["probe_ids"]) == list(probes)
                      and str(z["hashes"]) == json.dumps(hashes, sort_keys=True))
            if not ok:
                ps = np.zeros((len(probes), len(cands), len(K.STATS), C))
                for i, iid in enumerate(probes):
                    img = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)[0]
                    for j, c in enumerate(cands):
                        activate(c)
                        ps[i, j] = K.class_stats(B.scores(model, img))
                    activate(None)
                np.savez_compressed(pp, stats=ps, cands=np.array(cands), probe_ids=np.array(list(probes)),
                                    hashes=np.array(json.dumps(hashes, sort_keys=True)))
                print(f"[testo P] statistiche senza etichette su {len(probes)} sonde")
            Rids = split_ids(cfg, m, "R")
            for v in variants:
                _c19_collect(cfg, od / f"R_{tagv(v)}", "R", v, Rids, cands, None, model, lut, C, hashes,
                             activate=activate)
            for v in variants:                     # frozen BEFORE any image of V is read
                ap = od / f"assign_{tagv(v)}.json"
                if ap.exists():
                    old = json.loads(ap.read_text())
                    if old["hashes"] != hashes or old["candidates"] != cands:
                        sys.exit(f"{ap}: fixed with another text encoder; delete the explore_text19 folder to start over")
                    continue
                R = K.Block(od / f"R_{tagv(v)}", cands, len(cands), C,
                            {"hashes": hashes, "assign_hash": None, "split": "R", "variant": v,
                             "vocabulary_size": C}).arrays(Rids)
                asg = K.choose_assignments(R["cms"], R["stats"], cands, seen, emb)
                asg["routes"] = T.with_priors(asg["routes"], C, seen)
                _write_json(ap, {**asg, "variant": v, "hashes": hashes, "n_images_R": len(Rids), "classes": names19,
                                 "fixed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                                 "note": "chosen on R before any image of V was read"})
                print(f"[testo] scelte per classe fissate su R per {v}: {ap.name}")
            Vids = split_ids(cfg, m, "V")
            for v in variants:
                asg = json.loads((od / f"assign_{tagv(v)}.json").read_text())
                routes = asg["routes"]
                extra = {f"{k}+mix": (lambda Em: (lambda: ti.inject(Em)))(T.mix(E, r)) for k, r in routes.items()}
                _c19_collect(cfg, od / f"V_{tagv(v)}", "V", v, Vids, cands, None, model, lut, C, hashes,
                             router=K.Router(routes), assign_hash=_sha_json(routes), activate=activate, extra=extra)
        finally:
            ti.reset()
            B.set_vocabulary(model, source_names(cfg))


def cmd_classes19_text_report(cfg, a):
    from mmhg import classes19 as K, textside as T
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = _c19_names(cfg)
    C = len(names19)
    cands = T.experts()
    od = out_dir(cfg) / "explore_text19"
    tagv = lambda v: v.replace(":", "_")                                 # noqa: E731
    diag = json.loads((od / "text_diagnostics.json").read_text()) if (od / "text_diagnostics.json").exists() else None
    pp = od / "probe_stats19.npz"
    probe = None
    if pp.exists():
        z = np.load(pp, allow_pickle=False)
        probe = {"stats": z["stats"], "cands": [str(c) for c in z["cands"]]}
    res, asg = {}, {}
    for v in cfg["utilities"]["variants"]:
        ap = od / f"assign_{tagv(v)}.json"
        if not ap.exists():
            sys.exit(f"{ap} missing: run classes19_text first")
        asg[v] = json.loads(ap.read_text())
        routes, hashes = asg[v]["routes"], asg[v]["hashes"]
        R = K.Block(od / f"R_{tagv(v)}", cands, len(cands), C, {"hashes": hashes, "assign_hash": None, "split": "R",
                                                               "variant": v, "vocabulary_size": C})
        cols = cands + K.Router(routes).columns + [f"{k}+mix" for k in routes]
        Vb = K.Block(od / f"V_{tagv(v)}", cols, len(cands), C,
                     {"hashes": hashes, "assign_hash": _sha_json(routes), "split": "V", "variant": v,
                      "vocabulary_size": C})
        res[v] = K.analyse(R.arrays(split_ids(cfg, m, "R")), Vb.arrays(split_ids(cfg, m, "V")), asg[v], names19, seen,
                           probe_stats=probe, n_boot=200 if cfg["_dry"] else int(cfg["e1"]["bootstrap"]))
    rd = T.reading_text(res)
    _write_json(od / "report_text19.json", {"note": "exploratory, outside the preregistration", "results": res,
                                            "reading": rd, "rule": T.RULE_TEXT, "diagnostics": diag})
    md = K.to_markdown(res, rd, asg, banner=banner(cfg)).replace("# Scelta per classe sulle 19 classi",
                                                                  "# Scelta per classe del testo sulle 19 classi", 1)
    md = md.replace(K.RULE_TEXT, T.RULE_TEXT)
    (od / "report_text19.md").write_text(md)
    print("\n".join(T.summary_lines(res, rd, diag)))
    print(f"report: {od / 'report_text19.md'}" + (" (dry run, not a result)" if cfg["_dry"] else ""))


def cmd_classes19_compare(cfg, a):
    """Novelty reading of the two exploratory 19-class studies (rule in mmhg/classes19.py, NOVELTY_TEXT): does a
    label-free choice for the unseen classes beat the choices a reviewer already knows? CPU, saved files only."""
    from mmhg import classes19 as K, textside as T
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, _ = _c19_names(cfg)
    C = len(names19)
    tagv = lambda v: v.replace(":", "_")                                 # noqa: E731
    nb = 200 if cfg["_dry"] else int(cfg["e1"]["bootstrap"])
    Vids = split_ids(cfg, m, "V")
    res, L = {"rule": K.NOVELTY_TEXT}, ["La parte nuova regge? (esplorativo, fuori dalla preregistrazione)"]
    studies = [("adattatori", "explore_classes19", None, ("seen_R",), ""),
               ("testo", "explore_text19", T, ("prior_u0+mix", "prior_u0.5+mix"), "+mix")]
    for label, folder, mod, baselines, suffix in studies:
        od = out_dir(cfg) / folder
        if not (od / "assign_shift_mixed.json").exists() and not (od / "assign_clean.json").exists():
            L.append(f"{label}: non ancora misurato")
            continue
        res[label] = {}
        for v in cfg["utilities"]["variants"]:
            ap = od / f"assign_{tagv(v)}.json"
            if not ap.exists():
                continue
            asg = json.loads(ap.read_text())
            routes, hashes = asg["routes"], asg["hashes"]
            cands = list(asg["candidates"])
            cols = cands + K.Router(routes).columns + ([f"{k}+mix" for k in routes] if suffix else [])
            Vb = K.Block(od / f"V_{tagv(v)}", cols, len(cands), C,
                         {"hashes": hashes, "assign_hash": _sha_json(routes), "split": "V", "variant": v,
                          "vocabulary_size": C})
            Rb = K.Block(od / f"R_{tagv(v)}", cands, len(cands), C,
                         {"hashes": hashes, "assign_hash": None, "split": "R", "variant": v, "vocabulary_size": C})
            R = Rb.arrays(split_ids(cfg, m, "R"))
            totR = R["cms"].sum(0)
            fixed = max(range(len(cands)), key=lambda j: (np.nan_to_num(K._miou(totR[j], range(C)), nan=-1.0), -j))
            V = Vb.arrays(Vids)
            V["fixed"] = cands[fixed]                                    # the best fixed candidate chosen on R
            r = K.novelty(V, baselines, suffix, n_boot=nb)
            res[label][v] = r
            L.append(f"{label}, variante {v} (fisso scelto su R: {r['fixed']})")
            for rc, d in r["routes"].items():
                parts = [f"sul fisso {K._pm(d['vs_fixed']['delta'])} ({K._pm(d['vs_fixed']['lo'])} … {K._pm(d['vs_fixed']['hi'])})"]
                parts += [f"su {b} {K._pm(d['vs_' + b]['delta'])} ({K._pm(d['vs_' + b]['lo'])} … {K._pm(d['vs_' + b]['hi'])})"
                          for b in baselines if "vs_" + b in d]
                L.append(f"  {rc}: " + "; ".join(parts))
        main = res[label].get("shift:mixed")
        if main is not None:
            L.append(f"  {label}: parte nuova {'REGGE' if main['new_part_holds'] else 'NON REGGE'} (regola fissata prima dei dati)")
    _write_json(out_dir(cfg) / "explore_novelty.json", res)
    print("\n".join(L))


def cmd_classes19_report(cfg, a):
    from mmhg import classes19 as K
    m = M.load_manifest(cfg["paths"]["manifest"])
    names19, seen = _c19_names(cfg)
    C = len(names19)
    cands, _, _, hashes = _c19_setup(cfg)
    od = out_dir(cfg) / "explore_classes19"
    tagv = lambda v: v.replace(":", "_")                                 # noqa: E731
    pp = od / "probe_stats19.npz"
    probe = None
    if pp.exists():
        z = np.load(pp, allow_pickle=False)
        probe = {"stats": z["stats"], "cands": [str(c) for c in z["cands"]]}
    res, asg = {}, {}
    for v in cfg["utilities"]["variants"]:
        ap = od / f"assign_{tagv(v)}.json"
        if not ap.exists():
            sys.exit(f"{ap} missing: run classes19 first")
        asg[v] = json.loads(ap.read_text())
        routes = {k: r for k, r in asg[v]["routes"].items() if r is not None}
        R = K.Block(od / f"R_{tagv(v)}", cands, len(cands), C, {"hashes": hashes, "assign_hash": None, "split": "R",
                                                               "variant": v, "vocabulary_size": C})
        Vb = K.Block(od / f"V_{tagv(v)}", cands + K.Router(routes).columns, len(cands), C,
                     {"hashes": hashes, "assign_hash": _sha_json(routes), "split": "V", "variant": v,
                      "vocabulary_size": C})
        res[v] = K.analyse(R.arrays(split_ids(cfg, m, "R")), Vb.arrays(split_ids(cfg, m, "V")), asg[v], names19, seen,
                           probe_stats=probe, n_boot=200 if cfg["_dry"] else int(cfg["e1"]["bootstrap"]))
    rd = K.reading(res)
    _write_json(od / "report19.json", {"note": "exploratory, outside the preregistration", "results": res,
                                       "reading": rd, "rule": K.RULE_TEXT})
    (od / "report19.md").write_text(K.to_markdown(res, rd, asg, banner=banner(cfg)))
    print("\n".join(K.summary_lines(res, rd)))
    print(f"report: {od / 'report19.md'}" + (" (dry run, not a result)" if cfg["_dry"] else ""))


# =====================================================================================================
# Preregistration of 2026-12-06: pilot, full experiment, verification
# =====================================================================================================
def _pdir(cfg, name) -> Path:
    d = out_dir(cfg) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def _sha_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def lib_entries(cfg, groups=("library", "second_seed", "reserve")):
    A = cfg["adapters"]
    return [c for g in groups for c in (A.get(g) or [])]


def dev_entries(cfg):
    return [c for c in lib_entries(cfg) if c["family"] in TF.DEV_FAMILIES]


def _e1_decision(cfg):
    p = out_dir(cfg) / "e1_clean.json"
    return json.loads(p.read_text()).get("decision") if p.exists() else None


def _require_e1(cfg, a):
    if cfg["_dry"]:
        return              # dry run: plumbing only, the gate applies to the real runs
    d = _e1_decision(cfg)
    if d == "CONTINUE":
        return
    if getattr(a, "ignore_e1", False):
        print(f"WARNING: margin check decision is {d!r}: running anyway because of --ignore-e1 (recorded)")
        (out_dir(cfg) / "e1_gate_overridden.json").write_text(json.dumps({"decision": d, "at": time.strftime("%Y-%m-%d %H:%M:%S")}))
        return
    sys.exit(f"margin check (E1) decision is {d!r}, not CONTINUE: the full experiment does not start "
             "(preregistration, section 5.2). --ignore-e1 overrides and records it.")


def _pairs(cfg):
    p = out_dir(cfg) / "regions" / "pairs.json"
    if not p.exists():
        sys.exit("pairs.json missing: run the `pairs` step first")
    d = json.loads(p.read_text())
    return [tuple(x) for x in d["pairs"]], d


def _regions_record(cfg):
    p = out_dir(cfg) / "regions" / "regions_P.json"
    if not p.exists():
        sys.exit("regions_P.json missing: run the `regions` step first")
    return json.loads(p.read_text())


def _probe_regions_checked(cfg, rec, pairs, iid, lab):
    from mmhg import regions as RG
    R = cfg.get("regions") or {}
    pr = RG.probe_regions(lab, pairs, iid, width=int(R.get("width_px", 8)), min_px=int(R.get("min_px", 256)))
    err = RG.check_regions(rec, iid, pr["meta"])
    if err:
        sys.exit(f"frozen regions changed: {err}")
    return pr


def _probe_ids(cfg, m, n=None):
    ids = list(m["splits"]["P"])
    if cfg["_dry"]:
        ids = ids[:min(len(ids), 4)]
    return ids if n is None else ids[:min(n, len(ids))]


def _load_bank(cfg, model, ids):
    from mmhg import s2corr_bridge as B
    idx = json.loads((out_dir(cfg) / "adapters" / "index.json").read_text())
    missing = [c for c in ids if c not in idx]
    if missing:
        sys.exit(f"adapters not trained yet: {missing}")
    bank = B.install_lora(model, list(ids), cfg["adapters"]["rank"], cfg["adapters"]["alpha"])
    for c in ids:
        assert bank.load_candidate(c, idx[c]["path"]) == idx[c]["hash"], f"hash mismatch {c}"
    return bank, idx


def cmd_pairs(cfg, a):
    """Competitor k of each class c: the class the base confuses most often with c on T (frozen)."""
    from mmhg import regions as RG, s2corr_bridge as B
    from mmhg.evaluation import confusion
    od = _pdir(cfg, "regions")
    out = od / "pairs.json"
    if out.exists() and not a.force:
        print(f"pairs already frozen: {json.loads(out.read_text())['pairs']}")
        return
    m = M.load_manifest(cfg["paths"]["manifest"])
    ids = split_ids(cfg, m, "T")
    mx = (cfg.get("regions") or {}).get("pairs_max_images")
    if mx and not cfg["_dry"] and len(ids) > int(mx):
        ids = sorted(sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())[:int(mx)])
    names = source_names(cfg)
    C = len(names)
    part = od / "pairs_partial.npz"
    cm, done = np.zeros((C, C), np.int64), 0
    if part.exists() and not a.force:
        z = np.load(part)
        if int(z["n_total"]) == len(ids):
            cm, done = z["cm"], int(z["done"])
            print(f"resuming the confusion on T at image {done}/{len(ids)}")
    with guard(cfg):
        model = load_model(cfg)
        t0 = time.time()
        for i in range(done, len(ids)):
            img, lab = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], ids[i])
            cm += confusion(B.predict(model, img), lab, C)
            if (i + 1) % 100 == 0 or i + 1 == len(ids):
                np.savez(part, cm=cm, done=i + 1, n_total=len(ids))
                print(f"confusion on T: {i + 1}/{len(ids)} images ({time.time() - t0:.0f}s)", flush=True)
    pairs = RG.competitor_pairs(cm)
    rec = {"pairs": [[int(c), int(k)] for c, k in pairs], "names": {str(c): f"{names[c]} -> {names[k]}" for c, k in pairs},
           "confusion_T": cm.tolist(), "n_images_T": len(ids), "manifest_hash": m["manifest_hash"],
           "base_sha256": file_sha256(cfg["base"]["weights"]), "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "dry_run": cfg["_dry"]}
    rec["hash"] = _sha_json({k: rec[k] for k in ("pairs", "confusion_T", "manifest_hash", "base_sha256")})
    _write_json(out, rec)
    print(json.dumps(rec["names"], indent=1))


def cmd_regions(cfg, a):
    """Regions of every probe for the frozen pairs (counts + mask hashes), and previews for the visual check."""
    from PIL import Image
    from mmhg import regions as RG, s2corr_bridge as B
    m = M.load_manifest(cfg["paths"]["manifest"])
    pairs, prec = _pairs(cfg)
    names = source_names(cfg)
    R = cfg.get("regions") or {}
    width, min_px = int(R.get("width_px", 8)), int(R.get("min_px", 256))
    od = _pdir(cfg, "regions")
    out = od / "regions_P.json"
    if out.exists() and not a.force:
        rec = json.loads(out.read_text())
        print(f"regions already frozen ({rec['hash'][:12]}), {len(rec['images'])} probes")
        return
    prev = _pdir(cfg, "regions/preview")
    per, lh = {}, {}
    n_prev = int(R.get("preview_probes", 8))
    with guard(cfg):
        for n, iid in enumerate(_probe_ids(cfg, m)):
            img, lab = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)
            lh[iid] = M.sha256_file(str(Path(cfg["paths"]["cs7_labels"]) / f"{iid}_cs7.png"))
            pr = RG.probe_regions(lab, pairs, iid, width=width, min_px=min_px, with_random=False)
            per[iid] = pr["meta"]
            if n < n_prev:
                for c, k in pairs:
                    ov = RG.overlay(img, pr["regions"][c])
                    h, w = ov.shape[:2]
                    im = Image.fromarray(ov).resize((1024, int(round(1024 * h / w))), Image.BILINEAR)
                    im.save(prev / f"{iid.replace('/', '__')}__{names[c]}_vs_{names[k]}.jpg", quality=88)
    rec = RG.regions_record(per, pairs, width, min_px, lh)
    rec["pairs_hash"] = prec["hash"]
    _write_json(out, rec)
    counts = {r: int(sum(1 for d in per.values() for c in d.values() if c[r]["n_px"] > 0)) for r in RG.REGIONS}
    print(f"regions frozen ({rec['hash'][:12]}): non-empty regions over {len(per)} probes x {len(pairs)} pairs: {counts}")
    print(f"previews for the visual check: {prev} (interior green, boundary yellow, background red)")


def _readout_of(f: Path):
    """The readout recorded in a partial .npz file (None for files written before 2026-12-09)."""
    try:
        with np.load(f) as z:
            return str(z["readout"]) if "readout" in z.files else None
    except Exception:
        return None


def _archive_other_readout(od: Path, part: Path, readout: str):
    """Keep, never overwrite, a pilot computed with another readout: its report, figure, decision, measures and
    partial files move to pilot/superseded/<time>/ before the pilot is measured again."""
    import shutil
    meta_f = od / "measures_meta.json"
    old_meta = json.loads(meta_f.read_text()) if meta_f.exists() else None
    top_stale = old_meta is not None and old_meta.get("readout") != readout
    stale = [f for f in sorted(part.glob("*.npz")) if _readout_of(f) != readout]
    if not (top_stale or stale):
        return
    arch = od / "superseded" / time.strftime("%Y%m%d_%H%M%S")
    (arch / "partial").mkdir(parents=True)
    if top_stale:
        for name in ("measures.npz", "measures_meta.json", "report.md", "report.json", "figure_scatter.png", "decision.json"):
            if (od / name).exists():
                shutil.move(str(od / name), str(arch / name))
    for f in stale:
        shutil.move(str(f), str(arch / "partial" / f.name))
    before = "z = logit(p), 1 - p by subtraction (before 2026-12-09)"
    olds = {_readout_of(arch / "partial" / f.name) or before for f in stale}
    if top_stale:
        olds.add(old_meta.get("readout") or before)
    _write_json(arch / "why.json", {"reason": "readout changed", "readout_before": sorted(olds), "readout_now": readout,
                                    "moved_at": time.strftime("%Y-%m-%d %H:%M:%S"), "top_level_files_moved": top_stale,
                                    "partial_files": [f.name for f in stale]})
    print(f"pilot measured with another readout: previous files kept in {arch}")


def cmd_pilot_block(cfg, a):
    """Block of the pilot adapter with the largest ||D_b||, fixed BEFORE any readout is computed."""
    from mmhg import s2corr_bridge as B
    P_ = cfg["pilot"]
    od = _pdir(cfg, "pilot")
    out = od / "block_choice.json"
    with guard(cfg):
        model = load_model(cfg)
        bank, idx = _load_bank(cfg, model, [P_["adapter"]])
        norms = bank.block_norms(P_["adapter"])
    b = max(norms, key=lambda k: (norms[k], -k))
    rec = {"adapter": P_["adapter"], "adapter_hash": idx[P_["adapter"]]["hash"], "block": int(b),
           "block_norms": {str(k): v for k, v in norms.items()}, "chosen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
           "rule": "largest Frobenius norm of D restricted to the block (q and v projections)"}
    if out.exists() and not a.force:
        old = json.loads(out.read_text())
        if old["adapter_hash"] != rec["adapter_hash"]:
            sys.exit("block_choice.json belongs to another version of the adapter: --force only if no readout was looked at")
        print(f"block already chosen on {old['chosen_at']}: {old['block']}")
        return
    _write_json(out, rec)
    print(f"pilot block: {b} (norms {', '.join(f'{k}:{v:.4f}' for k, v in norms.items())})")


def cmd_pilot_measure(cfg, a):
    """E of the block at alpha in (0.25, 0.5, 1), E of the whole adapter, J_b and J (backward per readout),
    central differences on the first probes. Eval mode, fp32 without TF32. Resumable per probe."""
    import torch
    from mmhg import probes as P, regions as RG, s2corr_bridge as B
    P_ = cfg["pilot"]
    m = M.load_manifest(cfg["paths"]["manifest"])
    pairs, _ = _pairs(cfg)
    rec = _regions_record(cfg)
    od = _pdir(cfg, "pilot")
    if not (od / "block_choice.json").exists():
        sys.exit("run pilot_block first (the block is fixed before any readout)")
    choice = json.loads((od / "block_choice.json").read_text())
    ad, blk = choice["adapter"], int(choice["block"])
    alphas = [float(x) for x in P_["alphas"]]
    probes = _probe_ids(cfg, m, int(P_["n_probes"]))
    n_fd = min(int(P_["fd_images"]), len(probes))
    part = _pdir(cfg, "pilot/partial")
    _archive_other_readout(od, part, B.READOUT)
    nP, nR = len(pairs), len(RG.REGIONS)
    counts = {"forward": 0, "backward": 0, "forward_with_graph": 0}
    t0 = time.time()
    with guard(cfg), B.exact_fp32():
        model = load_model(cfg)
        B.exact_fp32_settle()
        bank, idx = _load_bank(cfg, model, [ad])
        if idx[ad]["hash"] != choice["adapter_hash"]:
            sys.exit("the adapter changed after the block was chosen")
        bidx = bank.blocks().index(blk)
        dst = P.correction_stacks(bank, [ad])
        for i, iid in enumerate(probes):
            f = part / f"{i:03d}.npz"
            if f.exists() and not a.force and _readout_of(f) == B.READOUT:
                continue
            img, lab = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)
            pr = _probe_regions_checked(cfg, rec, pairs, iid, lab)
            slots = P.make_slots(pr["regions"], pairs, RG.REGIONS, next(model.parameters()).device)
            configs = {f"block@{al:g}": (ad, al, [blk]) for al in alphas}
            configs["full@1"] = (ad, 1.0, None)
            m0, E = P.measure_E(model, bank, img, [slots], configs)
            J, _ = P.sensitivity_J(model, bank, img, slots, dst)
            fd = P.central_difference(model, bank, img, slots, ad, blk, float(P_["fd_eps"])) if i < n_fd else None
            np.savez(f, image_id=iid,
                     E_block=np.stack([P.scatter_slots(E[f"block@{al:g}"][0], slots, nP, nR) for al in alphas]),
                     E_full=P.scatter_slots(E["full@1"][0], slots, nP, nR),
                     J_block=P.scatter_slots(J[:, 0, bidx], slots, nP, nR),
                     J_full=P.scatter_slots(J[:, 0].sum(-1), slots, nP, nR),
                     fd=P.scatter_slots(fd, slots, nP, nR) if fd is not None else np.full((nP, nR), np.nan),
                     m0=P.scatter_slots(m0[0], slots, nP, nR), n_slots=len(slots), readout=B.READOUT,
                     n_forward=1 + len(configs) + (2 if fd is not None else 0), n_backward=len(slots))
            print(f"[pilot] probe {i + 1}/{len(probes)} {iid}: {len(slots)} readouts ({time.time() - t0:.0f}s)", flush=True)
    files = [part / f"{i:03d}.npz" for i in range(len(probes))]
    stale = [f.name for f in files if _readout_of(f) != B.READOUT]
    if stale:
        sys.exit(f"pilot files computed with another readout: {stale}")
    zs = [np.load(f) for f in files]
    for z in zs:
        counts["forward"] += int(z["n_forward"]); counts["backward"] += int(z["n_backward"]); counts["forward_with_graph"] += 1
    arr = {k: np.stack([z[k] for z in zs]) for k in ("E_block", "E_full", "J_block", "J_full", "m0")}
    arr["E_block"] = np.moveaxis(arr["E_block"], 1, 0)                     # [n_alpha, P, pairs, regions]
    arr["fd"] = np.stack([zs[i]["fd"] for i in range(n_fd)])
    arr["J_fd"] = arr["J_block"][:n_fd]
    np.savez_compressed(od / "measures.npz", **arr)
    meta = {"adapter": ad, "adapter_hash": choice["adapter_hash"], "block": blk, "block_chosen_at": choice["chosen_at"],
            "alphas": alphas, "pairs": [list(p) for p in pairs], "regions": list(RG.REGIONS),
            "probe_ids": [str(z["image_id"]) for z in zs], "n_probes": len(zs), "fd_images": n_fd, "fd_eps": float(P_["fd_eps"]),
            "n_forward": counts["forward"], "n_backward": counts["backward"], "n_forward_with_graph": counts["forward_with_graph"],
            "arithmetic": "eval, fp32 senza TF32, senza autocast", "readout": B.READOUT,
            "regions_hash": rec["hash"], **common_meta(cfg, m)}
    _write_json(od / "measures_meta.json", meta)
    print(f"pilot measures: {len(zs)} probes, {counts['forward']} forward, {counts['backward']} backward")


def cmd_pilot_report(cfg, a):
    from mmhg import pilot as PL
    od = _pdir(cfg, "pilot")
    if not (od / "measures.npz").exists():
        sys.exit("run pilot_measure first")
    z = dict(np.load(od / "measures.npz"))
    meta = json.loads((od / "measures_meta.json").read_text())
    res = PL.analyse(z, meta, cfg["pilot"])
    PL.figure(z, res, str(od / "figure_scatter.png"), banner=banner(cfg))
    PL.write(res, str(od / "report"), banner=banner(cfg))
    _write_json(od / "decision.json", {"j_status": res["j_status"], "decision": res["decision"],
                                       "dry_run": cfg["_dry"], "at": time.strftime("%Y-%m-%d %H:%M:%S")})
    cc = res["code_check"]
    check = {True: "ok", False: "FAILED"}.get(cc["passed"],
                                             f"not run: no point with |J| >= {cfg['pilot']['min_abs_j']:g}, "
                                             f"largest |J| {cc['max_abs_j']:.2g}")
    print(f"PILOT{' (dry run, not a result)' if cfg['_dry'] else ''}: {res['decision']} (code check {check})")
    if cc["passed"] is not None:
        print(f"code check: {cc['n_points']} points with |J| >= {cfg['pilot']['min_abs_j']:g}, max rel err "
              f"{cc['max_rel_err']:.4f}, median {cc['median_rel_err']:.4f}, tolerance {cc['tolerance']:g}")
    print(f"report: {od / 'report.md'}")


def cmd_pilot_diag(cfg, a):
    """Why did the pilot's code check fail? On the pilot's central-difference probes, with the same adapter, block
    and readouts: central differences at eps = 1e-2, 3e-2, 1e-1 with z computed two ways (now: 1 - p from the window
    logits; before 2026-12-09: 1 - p by subtraction), J for both, two identical forward passes (determinism), and
    per readout the share of pixels where class c or k has z > 9.21 (1 - p < 1e-4) or sits at the clamp
    (|z| >= 13.8). Writes pilot/diagnosis.json and .md; changes nothing else (no decision, no partial file)."""
    import statistics
    import torch
    from mmhg import probes as P, regions as RG, s2corr_bridge as B
    P_ = cfg["pilot"]
    m = M.load_manifest(cfg["paths"]["manifest"])
    pairs, _ = _pairs(cfg)
    rec = _regions_record(cfg)
    od = _pdir(cfg, "pilot")
    if not (od / "block_choice.json").exists():
        sys.exit("run pilot_block first (the block is fixed before any readout)")
    choice = json.loads((od / "block_choice.json").read_text())
    ad, blk = choice["adapter"], int(choice["block"])
    probes = _probe_ids(cfg, m, int(P_["n_probes"]))[:int(P_["fd_images"])]
    epss = (1e-2, 3e-2, 1e-1)
    min_abs, tol = float(P_["min_abs_j"]), float(P_["code_check_rel_tol"])
    rows, det = [], {"new": 0.0, "old": 0.0}
    t0 = time.time()
    with guard(cfg), B.exact_fp32():
        model = load_model(cfg)
        B.exact_fp32_settle()
        bank, idx = _load_bank(cfg, model, [ad])
        if idx[ad]["hash"] != choice["adapter_hash"]:
            sys.exit("the adapter changed after the block was chosen")
        bidx = bank.blocks().index(blk)
        dst = P.correction_stacks(bank, [ad])
        dev = next(model.parameters()).device

        def both(img, alpha):
            B.require_exact_fp32()
            with torch.no_grad():
                bank.activate_scaled(ad, alpha, [blk])
                zn, zo = B.readout_logits(model, img, with_old=True)
                bank.activate(None)
            return zn, zo

        for i, iid in enumerate(probes):
            img, lab = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)
            pr = _probe_regions_checked(cfg, rec, pairs, iid, lab)
            slots = P.make_slots(pr["regions"], pairs, RG.REGIONS, dev)
            zn0, zo0 = both(img, 0.0)
            zn1, zo1 = both(img, 0.0)
            det["new"] = max(det["new"], float((zn0 - zn1).abs().max()))
            det["old"] = max(det["old"], float((zo0 - zo1).abs().max()))
            r0n, r0o = P.readout_vector(zn0, slots), P.readout_vector(zo0, slots)
            fdn, fdo = {}, {}
            for e in epss:
                (pn, po), (mn, mo) = both(img, e), both(img, -e)
                fdn[e] = ((P.readout_vector(pn, slots) - P.readout_vector(mn, slots)) / (2 * e)).double().cpu().numpy()
                fdo[e] = ((P.readout_vector(po, slots) - P.readout_vector(mo, slots)) / (2 * e)).double().cpu().numpy()
            Jn, _ = P.sensitivity_J(model, bank, img, slots, dst)
            Jo, _ = P.sensitivity_J(model, bank, img, slots, dst, old_readout=True)
            flat = zn0.reshape(zn0.shape[0], -1)
            for si, s_ in enumerate(slots):
                zc, zk = flat[s_.c, s_.idx], flat[s_.k, s_.idx]
                rows.append({"probe": iid, "pair": [s_.c, s_.k], "region": RG.REGIONS[s_.region], "n_px": int(len(s_.idx)),
                             "J_new": float(Jn[si, 0, bidx]), "J_old": float(Jo[si, 0, bidx]),
                             "m0_new": float(r0n[si]), "m0_old": float(r0o[si]),
                             "fd_new": {f"{e:g}": float(fdn[e][si]) for e in epss},
                             "fd_old": {f"{e:g}": float(fdo[e][si]) for e in epss},
                             "share_near_1": float(((zc > 9.21) | (zk > 9.21)).double().mean()),
                             "share_clamped": float(((zc.abs() >= 13.8) | (zk.abs() >= 13.8)).double().mean())})
            print(f"[pilot_diag] probe {i + 1}/{len(probes)} {iid}: {len(slots)} readouts ({time.time() - t0:.0f}s)", flush=True)

    def errs(kind, e):
        big = [r for r in rows if abs(r[f"J_{kind}"]) >= min_abs]
        return [abs(r[f"fd_{kind}"][f"{e:g}"] - r[f"J_{kind}"]) / abs(r[f"J_{kind}"]) for r in big], big

    summary = {}
    for kind in ("old", "new"):
        for e in epss:
            rel, _ = errs(kind, e)
            summary[f"{kind}@{e:g}"] = {"n_points": len(rel), "max_rel_err": max(rel) if rel else float("nan"),
                                       "median_rel_err": statistics.median(rel) if rel else float("nan"),
                                       "n_over_tolerance": int(sum(x > tol for x in rel))}
    big_new = [r for r in rows if abs(r["J_new"]) >= min_abs]
    jdiff = [abs(r["J_old"] - r["J_new"]) / abs(r["J_new"]) for r in big_new]
    rel_old, big_old = errs("old", 1e-2)
    near_bad = [r["share_near_1"] for r, x in zip(big_old, rel_old) if x > tol]
    near_ok = [r["share_near_1"] for r, x in zip(big_old, rel_old) if x <= tol]
    res = {"adapter": ad, "block": blk, "probes": probes, "eps": list(epss), "tolerance": tol, "min_abs_j": min_abs,
           "readout_now": B.READOUT, "readout_before": "z = logit(p), 1 - p by subtraction",
           "summary": summary, "determinism_max_abs_diff": det,
           "J_old_vs_new_rel_diff": {"max": max(jdiff) if jdiff else float("nan"),
                                     "median": statistics.median(jdiff) if jdiff else float("nan")},
           "share_near_1_median": {"old_over_tolerance": statistics.median(near_bad) if near_bad else float("nan"),
                                   "old_within_tolerance": statistics.median(near_ok) if near_ok else float("nan")},
           "rows": rows, "seconds": time.time() - t0, **common_meta(cfg, m)}
    _write_json(od / "diagnosis.json", res)
    L = ["# Diagnosi del controllo del codice del pilot\n",
         f"Adattatore `{ad}`, blocco {blk}, sonde {', '.join(probes)}. Stesse letture del pilot; nessuna decisione cambia.\n",
         "| Lettura | ε | Punti con \\|J\\| ≥ 0,05 | Errore relativo massimo | Mediano | Oltre l'1% |", "|---|---|---|---|---|---|"]
    for kind, name in (("old", "vecchia (1 − p per sottrazione)"), ("new", "nuova (1 − p dalle finestre)")):
        for e in epss:
            st = summary[f"{kind}@{e:g}"]
            L.append(f"| {name} | {e:g} | {st['n_points']} | {st['max_rel_err']:.4f} | {st['median_rel_err']:.4f} | "
                     f"{st['n_over_tolerance']} |")
    L.append("")
    L.append(f"Due passate identiche, differenza massima di z: nuova {det['new']:.2e}, vecchia {det['old']:.2e}.\n")
    L.append(f"J vecchia contro J nuova (punti con |J| ≥ 0,05): differenza relativa massima "
             f"{res['J_old_vs_new_rel_diff']['max']:.2e}, mediana {res['J_old_vs_new_rel_diff']['median']:.2e}.\n")
    if near_bad:
        L.append(f"Quota mediana di pixel con c o k quasi certi (z > 9,21, cioè 1 − p < 1e-4): "
                 f"{res['share_near_1_median']['old_over_tolerance']:.2f} nelle letture che con la lettura vecchia ad "
                 f"ε = 0,01 superano l'1%, {res['share_near_1_median']['old_within_tolerance']:.2f} nelle altre.\n")
    else:
        L.append("Con la lettura vecchia ad ε = 0,01 nessuna lettura supera l'1%.\n")
    (od / "diagnosis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[2:]))                     # short enough to copy from the terminal
    print(f"diagnosis: {od / 'diagnosis.md'}")


def cmd_train_full(cfg, a):
    """Second seed of every development family + the two verification-only families (haze, jpeg)."""
    _require_e1(cfg, a)
    cands = lib_entries(cfg, ("second_seed", "reserve"))
    clash = {c["id"] for c in cands} & {c["id"] for c in all_candidates(cfg)}
    if clash:
        sys.exit(f"ids already used in adapters.library: {sorted(clash)}")
    _train_list(cfg, a, cands, "_noop_unchanged_after_full", reinit=bool(cfg["adapters"].get("seeded_init", False)))


def _j_wanted(cfg) -> bool:
    if cfg["_dry"]:
        return True         # dry run: test the code path of J whatever the pilot said
    w = (cfg.get("signatures") or {}).get("compute_j", "auto")
    if isinstance(w, bool):
        return w
    p = out_dir(cfg) / "pilot" / "decision.json"
    if not p.exists():
        sys.exit("signatures.compute_j is 'auto' but the pilot has no decision yet: run pilot_report first")
    d = json.loads(p.read_text())
    if d.get("j_status") == "code_error":
        sys.exit("the pilot found an error in the code of J: fix it and rerun the pilot before the signatures")
    if d.get("j_status") == "not_evaluable":
        sys.exit("Il pilot non ha potuto applicare le sue regole (vedi pilot/report.md): la preregistrazione non copre "
                 "questo caso. Decidi se calcolare J e scrivi signatures.compute_j: true oppure false nel config "
                 "prima di lanciare le firme; la scelta resta registrata nel blocco della verifica.")
    return d.get("j_status") == "keep"


def cmd_signatures(cfg, a):
    """Readout signatures of the whole library on the probes: E at the configured alphas (regions and random
    partition), J by block when the pilot kept J. Eval, fp32 without TF32. Resumable per probe."""
    from mmhg import probes as P, regions as RG, s2corr_bridge as B
    from mmhg.budget import Budget
    _require_e1(cfg, a)
    m = M.load_manifest(cfg["paths"]["manifest"])
    pairs, _ = _pairs(cfg)
    rec = _regions_record(cfg)
    want_j = _j_wanted(cfg)
    cands = [c["id"] for c in lib_entries(cfg)]
    alphas = [float(x) for x in cfg["signatures"]["alphas"]]
    if 1.0 not in alphas:
        sys.exit("signatures.alphas must contain 1.0")
    od = _pdir(cfg, "signatures")
    part = _pdir(cfg, "signatures/partial")
    probes = _probe_ids(cfg, m)
    nP, nR = len(pairs), len(RG.REGIONS)
    bud = Budget()
    with guard(cfg), B.exact_fp32():
        model = load_model(cfg)
        B.exact_fp32_settle()
        bank, idx = _load_bank(cfg, model, cands)
        nb = len(bank.blocks())
        dst = P.correction_stacks(bank, cands) if want_j else None
        dstats = {c: bank.weight_stats(c).numpy().tolist() for c in cands}
        for i, iid in enumerate(probes):
            f = part / f"{i:03d}.npz"
            if f.exists() and not a.force and _readout_of(f) == B.READOUT:
                z = np.load(f)
                if list(z["cands"]) == cands and bool(z["has_j"]) == want_j:
                    continue
            img, lab = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)
            pr = _probe_regions_checked(cfg, rec, pairs, iid, lab)
            dev = next(model.parameters()).device
            reg = P.make_slots(pr["regions"], pairs, RG.REGIONS, dev)
            rnd = P.make_slots(pr["random"], pairs, RG.REGIONS, dev)
            configs = {f"{c}@{al:g}": (c, al, None) for c in cands for al in alphas}
            with bud.track("E_forward", n=1 + len(configs)):
                m0, E = P.measure_E(model, bank, img, [reg, rnd], configs)
            Ereg = np.stack([np.stack([P.scatter_slots(E[f"{c}@{al:g}"][0], reg, nP, nR) for al in alphas]) for c in cands])
            Ernd = np.stack([P.scatter_slots(E[f"{c}@1"][1], rnd, nP, nR) for c in cands])
            if want_j:
                with bud.track("J_backward", n=len(reg)):
                    J, _ = P.sensitivity_J(model, bank, img, reg, dst)
                Jb = np.moveaxis(P.scatter_slots(J, reg, nP, nR), 2, 0)        # [n_cand, pairs, regions, n_blocks]
            else:
                Jb = np.full((len(cands), nP, nR, nb), np.nan)
            npx = np.zeros((nP, nR))
            for s_ in reg:
                npx[s_.pair, s_.region] = len(s_.idx)
            np.savez(f, image_id=iid, cands=np.array(cands), has_j=want_j, E=Ereg, E_rand=Ernd, J_blocks=Jb, n_px=npx,
                     readout=B.READOUT,
                     m0=P.scatter_slots(m0[0], reg, nP, nR), n_forward=1 + len(configs), n_backward=len(reg) if want_j else 0)
            print(f"[signatures] probe {i + 1}/{len(probes)}: {len(reg)} readouts, {len(cands)} adapters", flush=True)
    zs = [np.load(part / f"{i:03d}.npz") for i in range(len(probes))]
    out = {"E": np.stack([z["E"] for z in zs], 2),                 # [n_cand, n_alpha, P, pairs, regions]
           "E_rand": np.stack([z["E_rand"] for z in zs], 1),       # [n_cand, P, pairs, regions]
           "J_blocks": np.stack([z["J_blocks"] for z in zs], 1),   # [n_cand, P, pairs, regions, n_blocks]
           "n_px": np.stack([z["n_px"] for z in zs]), "m0": np.stack([z["m0"] for z in zs]),
           "alphas": np.array(alphas), "cands": np.array(cands)}
    np.savez_compressed(od / "readouts.npz", **out)
    bud.save(str(od / "budget.json"))
    secs = sum(r["seconds"] for r in bud.records.values())
    meta = {"candidates": cands, "candidate_hashes": {c: idx[c]["hash"] for c in cands}, "alphas": alphas, "has_j": want_j,
            "pairs": [list(p) for p in pairs], "regions": list(RG.REGIONS), "probe_ids": [str(z["image_id"]) for z in zs],
            "n_forward": int(sum(int(z["n_forward"]) for z in zs)), "n_backward": int(sum(int(z["n_backward"]) for z in zs)),
            "seconds_this_run": secs, "dstats": dstats, "readout": B.READOUT, "regions_hash": rec["hash"],
            **common_meta(cfg, m)}
    _write_json(od / "readouts_meta.json", meta)
    print(f"signatures: {len(cands)} adapters x {len(zs)} probes; J {'computed' if want_j else 'NOT computed (pilot)'}")


def _variant_ok(variant: str, verification: bool):
    if variant.startswith("shift:") and variant.split(":", 1)[1] == "verify" and not verification:
        raise ValueError("the verification variant is only for the verification step")


def _image_family(iid: str, variant: str) -> str:
    if variant == "clean":
        return "clean"
    fam = variant.split(":", 1)[1]
    if fam == "mixed":
        return TF.mixed_family(iid)
    if fam == "verify":
        return TF.verification_family(iid)
    return fam


def _transform_query(iid, img, lab, variant, seed):
    fam = _image_family(iid, variant)
    if fam == "clean":
        return img, lab
    rng = np.random.default_rng(TF.shifted_variant_seed(iid, fam, seed))
    im2, lb2, _ = TF.transform(fam, img, lab, rng, "shift")
    return im2, lb2


class _Ctx:
    """Context store of one (split, variant): pooled CLIP feature + score statistics of the base, per image."""

    def __init__(self, path):
        self.path = Path(path)
        self.d = {}
        self.seconds, self.n_timed = 0.0, 0         # time of the pooled CLIP feature (the online cost of the context)
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self.d = {str(i): (f, s) for i, f, s in zip(z["ids"], z["feats"], z["stats"])}

    def save(self):
        if not self.d:
            return
        ids = sorted(self.d)
        tmp = self.path.with_name(self.path.name + ".tmp.npz")
        np.savez_compressed(tmp, ids=np.array(ids), feats=np.stack([self.d[i][0] for i in ids]),
                            stats=np.stack([self.d[i][1] for i in ids]))
        os.replace(tmp, self.path)


def _collect_prereg(cfg, a, prefix, split, ids, variant, cands, bank, model, loader, num_classes, ctx=None,
                    donor=None, donor_ok=(), save_every=20, tag=""):
    """Per-image collection with resume at the (image, candidate) level. ctx: _Ctx to fill for the base.
    donor: UtilityTable whose rows are copied for candidates in donor_ok (same adapter hash)."""
    from mmhg import s2corr_bridge as B
    from mmhg.evaluation import confusion, split_column
    from mmhg.utility import UtilityTable
    t = UtilityTable.load(prefix) if os.path.exists(prefix + ".csv") else UtilityTable(num_classes)
    have = {(r["split"], r["variant"], r["image_id"], r["candidate"]) for r in t.rows}
    dk = {}
    if donor is not None:
        for k, r in enumerate(donor.rows):
            if r["candidate"] in donor_ok:
                dk[(r["split"], r["variant"], r["image_id"], r["candidate"])] = k
    rid = f"prereg-{time.strftime('%Y%m%d-%H%M%S')}"
    t0, n_new = time.time(), 0
    for n, iid in enumerate(ids):
        need = [c for c in cands if (split, variant, iid, c) not in have]
        need_ctx = ctx is not None and iid not in ctx.d
        if not need and not need_ctx:
            continue
        img, lab = loader(iid)
        img, lab = _transform_query(iid, img, lab, variant, cfg["utilities"]["shift_seed"])
        col = split_column(lab)
        grp = M.sequence_of(iid)
        for c in need:
            key = (split, variant, iid, c)
            if key in dk:
                r = donor.rows[dk[key]]
                t.add(r["run_id"], split, variant, iid, grp, c, r["role"], donor.cms[dk[key]], donor.cms_left[dk[key]])
                continue
            bank.activate(c)
            if c == "0" and need_ctx:
                p = B.scores(model, img)
                pred = p.argmax(0).cpu().numpy().astype(np.int64)
                t1 = time.perf_counter()
                feat = B.pooled_clip_feature(model, img)
                ctx.seconds += time.perf_counter() - t1; ctx.n_timed += 1
                ctx.d[iid] = (feat, B.vocab_stats(p))
                need_ctx = False
            else:
                pred = B.predict(model, img)
            t.add(rid, split, variant, iid, grp, c, "library", confusion(pred, lab, num_classes),
                  confusion(pred[:, :col], lab[:, :col], num_classes))
            n_new += 1
        if need_ctx:
            bank.activate(None)
            p = B.scores(model, img)
            ctx.d[iid] = (B.pooled_clip_feature(model, img), B.vocab_stats(p))
        bank.activate(None)
        if (n + 1) % save_every == 0:
            t.save(prefix, meta={"split": split, "variant": variant}); ctx and ctx.save()
            print(f"[{tag}{split} {variant}] {n + 1}/{len(ids)} images, {n_new} new inferences ({time.time() - t0:.0f}s)", flush=True)
    t.save(prefix, meta={"split": split, "variant": variant})
    if ctx is not None:
        ctx.save()
    return t


def cmd_collect_full(cfg, a):
    """R and V (clean and shift:mixed): the base + every development adapter (both seeds), with the context of the
    base. Rows of the margin check are reused when the adapter is the same (hash)."""
    from mmhg import s2corr_bridge as B
    from mmhg.utility import UtilityTable
    _require_e1(cfg, a)
    m = M.load_manifest(cfg["paths"]["manifest"])
    dev = [c["id"] for c in dev_entries(cfg)]
    od = _pdir(cfg, "full")
    donor, ok = None, ()
    if (out_dir(cfg) / "utilities.csv").exists():
        donor = UtilityTable.load(str(out_dir(cfg) / "utilities"))
        meta = json.loads((out_dir(cfg) / "utilities_meta.json").read_text())
        idx = json.loads((out_dir(cfg) / "adapters" / "index.json").read_text())
        ok = tuple(c for c in dev if meta.get("candidate_hashes", {}).get(c) == idx.get(c, {}).get("hash"))
    with guard(cfg):
        model = load_model(cfg)
        bank, idx = _load_bank(cfg, model, dev)
        loader = lambda iid: B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)  # noqa: E731
        for split in ("R", "V"):
            for variant in cfg["utilities"]["variants"]:
                _variant_ok(variant, False)
                ctx = _Ctx(od / f"context_{split}_{variant.replace(':', '_')}.npz")
                _collect_prereg(cfg, a, str(od / f"utilities_{split}_{variant.replace(':', '_')}"), split,
                                split_ids(cfg, m, split), variant, ["0"] + dev, bank, model, loader, len(source_names(cfg)),
                                ctx=ctx, donor=donor, donor_ok=ok)
    _write_json(od / "collect_meta.json", {"candidates": ["0"] + dev, "candidate_hashes": {c: idx[c]["hash"] for c in dev},
                                           "reused_from_margin_check": list(ok), **common_meta(cfg, m)})
    print(f"full development utilities: R, V x {cfg['utilities']['variants']} x {len(dev) + 1} candidates")


def cmd_centroids(cfg, a):
    """CLIP-centroid baseline (SemLA-like): mean pooled CLIP feature of T images altered as each adapter's training data."""
    from mmhg import s2corr_bridge as B
    _require_e1(cfg, a)
    m = M.load_manifest(cfg["paths"]["manifest"])
    n = 4 if cfg["_dry"] else int(cfg["selector"].get("centroid_images", 64))
    ids = sorted(sorted(m["splits"]["T"], key=lambda i: hashlib.sha256(f"centroid|{i}".encode()).hexdigest())[:n])
    ents = lib_entries(cfg)
    od = _pdir(cfg, "selector")
    out = {}
    with guard(cfg):
        model = load_model(cfg)
        for e in ents:
            fs = []
            for iid in ids:
                img, lab = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)
                rng = np.random.default_rng([int(e["seed"]), int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16), B._family_salt(e["family"])])
                im2, _, _ = TF.transform(e["family"], img, lab, rng, "train")
                fs.append(B.pooled_clip_feature(model, im2))
            out[e["id"]] = np.mean(fs, 0)
            print(f"[centroids] {e['id']}: {len(fs)} images", flush=True)
    np.savez_compressed(od / "centroids.npz", ids=np.array(list(out)), feats=np.stack(list(out.values())))


def _load_view(cfg, od, split, variant, cands, names, verification=False, prefix=None):
    from mmhg.selector import QueryView
    from mmhg.utility import UtilityTable
    tag = f"{split}_{variant.replace(':', '_')}"
    t = UtilityTable.load(prefix or str(od / f"utilities_{tag}"))
    imgs, groups, cc, Q, CM = t.matrix(split, variant)
    if cc != cands:
        cc_idx = [cc.index(c) for c in cands]
        Q, CM = Q[:, cc_idx], CM[:, cc_idx]
    ctx = _Ctx(od / f"context_{tag}.npz")
    missing = [i for i in imgs if i not in ctx.d]
    if missing:
        sys.exit(f"context missing for {len(missing)} images of {tag}: rerun the collection")
    fam = [_image_family(i, variant) for i in imgs]
    return QueryView(imgs, groups, cands, Q, fam, np.stack([ctx.d[i][0] for i in imgs]),
                     np.stack([ctx.d[i][1] for i in imgs]), CM)


def _signatures_obj(cfg):
    from mmhg.selector import Signatures
    sd = out_dir(cfg) / "signatures"
    if not (sd / "readouts.npz").exists():
        sys.exit("run the `signatures` step first")
    z = dict(np.load(sd / "readouts.npz"))
    meta = json.loads((sd / "readouts_meta.json").read_text())
    ents = {c["id"]: c for c in lib_entries(cfg)}
    cands = [str(c) for c in z["cands"]]
    return Signatures(z, cands, {c: ents[c]["family"] for c in cands}, {c: int(ents[c]["seed"]) for c in cands},
                      cfg["selector"]["swap"], {c: np.asarray(v, float) for c, v in meta["dstats"].items()}), meta


def _settings(cfg):
    """{setting: (selector fold, candidate adapters)}: one exclusion per development family, then the reserve
    families and the whole library with the selector trained on all development families."""
    ents = lib_entries(cfg)
    by_fam = {}
    for e in ents:
        by_fam.setdefault(e["family"], []).append(e["id"])
    out = {f"fold_{f}": (f, by_fam.get(f, [])) for f in TF.DEV_FAMILIES}
    for f in TF.RESERVE_FAMILIES:
        if by_fam.get(f):
            out[f] = ("all", by_fam[f])
    out["full"] = ("all", [e["id"] for e in ents])
    return out


def cmd_selector_dev(cfg, a):
    """Train F for every exclusion fold and signature variant on R, fix tau on V (development data only)."""
    import pickle
    from mmhg import selector as S
    _require_e1(cfg, a)
    od = out_dir(cfg) / "full"
    sd = _pdir(cfg, "selector")
    sigs, smeta = _signatures_obj(cfg)
    dev = [c["id"] for c in dev_entries(cfg)]
    cands = ["0"] + dev
    names = source_names(cfg)
    views = {sp: S.QueryView.concat([_load_view(cfg, od, sp, v, cands, names) for v in cfg["utilities"]["variants"]])
             for sp in ("R", "V")}
    cz = np.load(sd / "centroids.npz") if (sd / "centroids.npz").exists() else None
    centroids = {str(i): f for i, f in zip(cz["ids"], cz["feats"])} if cz is not None else None
    fam_of = {c: e["family"] for e in lib_entries(cfg) for c in [e["id"]]}
    variants = S.variants_for(sigs.j_available)
    grid = [float(x) for x in cfg["selector"]["tau_grid"]]
    models, summary = {}, {"variants": variants, "j_available": sigs.j_available, "folds": {}}
    for fold in TF.DEV_FAMILIES + ["all"]:
        train_ad = [c for c in dev if fam_of[c] != fold]
        keep_r = views["R"].fam != fold
        keep_v = views["V"].fam != fold
        R_, V_ = views["R"].subset(keep_r), views["V"].subset(keep_v)
        ctx = S.ContextEncoder(int(cfg["selector"]["context_pca"])).fit(R_.feats)
        fm, fs = {}, {"train_adapters": train_ad, "n_train_images": len(R_.ids), "n_tune_images": len(V_.ids), "variants": {}}
        for var in variants:
            X, y = S.design(R_, ctx, sigs, var, train_ad)
            sel = S.Selector(cfg["selector"]["model"]).fit(X, y)
            Gv = S.predicted_gains(sel, V_, ctx, sigs, var, train_ad)
            tau, table = S.tune_tau(Gv, V_, train_ad, grid)
            fm[var] = {"selector": sel, "tau": tau}
            fs["variants"][var] = {"tau": tau, "reg_V_at_tau": table[tau], "reg_V_by_tau": table, "n_train_rows": int(len(y))}
        ref = {}
        if centroids is not None:
            thr, ctab = S.tune_centroid(V_.feats, centroids, V_, train_ad)
            ref["clip_centroid_thr"] = thr
            fs["clip_centroid"] = {"thr": thr, "reg_V_at_thr": ctab[thr]}
        if fold != "all":                                  # best fixed on V among the excluded family's adapters and the base
            ex = [c for c in dev if fam_of[c] == fold]
            cols = [0] + [views["V"].col[c] for c in ex]
            mq = views["V"].Q[:, cols].mean(0)
            ref["best_fixed_V"] = (["0"] + ex)[int(mq.argmax())]
            fs["best_fixed_V"] = ref["best_fixed_V"]
        models[fold] = {"ctx": ctx, "variants": fm, "ref": ref}
        summary["folds"][fold] = fs
        print(f"[selector] fold {fold}: " + ", ".join(f"{v} tau={fm[v]['tau']:g} regV={fs['variants'][v]['reg_V_at_tau']:.2f}" for v in variants), flush=True)
    with open(sd / "models.pkl", "wb") as f:
        pickle.dump({"models": models, "variants": variants, "signature_meta_hash": _sha_json(smeta["candidate_hashes"])}, f)
    _write_json(sd / "dev_summary.json", summary)
    print(f"selectors saved: {sd / 'models.pkl'}")


def cmd_block_test(cfg, a):
    """Section 4.4 on development images (V, shift:mixed): derivative at theta + D, switch off the predicted block
    and a control block of similar norm, measure the false positive in the verified background."""
    import torch
    from mmhg import blocktest as BT, probes as P, regions as RG, s2corr_bridge as B
    from mmhg.utility import UtilityTable
    _require_e1(cfg, a)
    od = out_dir(cfg) / "full"
    bd = _pdir(cfg, "blocktest")
    pairs, _ = _pairs(cfg)
    dev = [c["id"] for c in dev_entries(cfg)]
    variant = "shift:mixed"
    t = UtilityTable.load(str(od / f"utilities_V_{variant.replace(':', '_')}"))
    imgs, groups, cc, Q, CM = t.matrix("V", variant)
    bt = cfg.get("block_test") or {}
    cases = BT.find_cases(CM, cc, dev, imgs, pairs, int(bt.get("cases_per_adapter", 4)), int(bt.get("min_fp_px", 500)))
    if cfg["_dry"]:
        cases = cases[:4]
    R = cfg.get("regions") or {}
    with guard(cfg), B.exact_fp32():
        model = load_model(cfg)
        B.exact_fp32_settle()
        bank, idx = _load_bank(cfg, model, dev)
        dev_t = next(model.parameters()).device
        blocks = bank.blocks()
        for case in cases:
            iid, c, k, ad = case["image_id"], case["c"], case["k"], case["adapter"]
            img, lab = B.load_pair(cfg["paths"]["cityscapes_root"], cfg["paths"]["cs7_labels"], iid)
            img, lab = _transform_query(iid, img, lab, variant, cfg["utilities"]["shift_seed"])
            regs = RG.pair_regions(lab, c, k, int(R.get("width_px", 8)), int(R.get("min_px", 256)))
            if not regs["background"].any():
                case["skipped"] = "sfondo verificato sotto la soglia di pixel"
                continue
            slots = P.make_slots({c: regs}, [(c, k)], RG.REGIONS, dev_t)
            slots = [s_ for s_ in slots if s_.region == 2]
            dst = P.correction_stacks(bank, [ad])
            Jat, _ = P.sensitivity_J(model, bank, img, slots, dst, at=(ad, 1.0))
            contrib = {b: float(Jat[0, 0, i]) for i, b in enumerate(blocks)}
            b_star = max(contrib, key=lambda b: (contrib[b], -b))
            norms = bank.block_norms(ad)
            b_ctrl = BT.control_block(norms, b_star)
            mask = torch.from_numpy(regs["background"]).to(dev_t)

            def run(skip):
                with torch.no_grad():
                    bank.activate_scaled(ad, 1.0, None, skip_blocks=skip)
                    p = B.scores(model, img)
                    z = B.logit(p)
                    mv = float(P.readout_vector(z, slots)[0])
                    fp = int(((p.argmax(0) == c) & mask).sum())
                    bank.activate(None)
                return mv, fp

            case["m_full"], case["fp_full"] = run(())
            case["m_without_pred"], case["fp_without_pred"] = run((b_star,))
            case["m_without_ctrl"], case["fp_without_ctrl"] = run((b_ctrl,))
            case.update({"block_pred": int(b_star), "block_ctrl": int(b_ctrl), "C_pred": contrib[b_star],
                         "C_ctrl": contrib[b_ctrl], "norm_pred": norms[b_star], "norm_ctrl": norms[b_ctrl],
                         "contributions": {str(b): v for b, v in contrib.items()}})
            print(f"[block test] {ad} {iid} {c}->{k}: block {b_star} vs {b_ctrl}", flush=True)
    grp = [M.sequence_of(x["image_id"]) for x in cases]
    res = {"cases": cases, "summary": BT.summarise(cases, grp, n_boot=200 if cfg["_dry"] else cfg["final"]["bootstrap"]),
           "variant": variant, "adapters": dev}
    BT.write(res, str(bd / "report"), banner=banner(cfg))
    print(f"BLOCK TEST: {res['summary']['verdict']}")


# ---------------------------------------------------------------------------------- verification lock
def _lock_inputs(cfg):
    """Files whose content fixes every development decision; the verification refuses to run if any changes."""
    od = out_dir(cfg)
    files = [cfg["paths"]["manifest"], cfg["paths"]["verification"], od / "regions" / "pairs.json",
             od / "regions" / "regions_P.json", od / "adapters" / "index.json", od / "signatures" / "readouts.npz",
             od / "selector" / "models.pkl", od / "selector" / "centroids.npz", od / "pilot" / "decision.json",
             od / "e1_clean.json", od / "e1_rule.json"]
    out = {}
    for f in files:
        f = Path(f)
        out[str(f)] = M.sha256_file(str(f)) if f.exists() else None
    sections = {k: cfg.get(k) for k in ("adapters", "regions", "pilot", "e1", "signatures", "selector", "final", "verification")}
    out["config_sections"] = _sha_json(sections)
    return out


def cmd_freeze(cfg, a):
    """Close development: hash every file that fixes a decision before the verification is opened."""
    _require_e1(cfg, a)
    lp = out_dir(cfg) / "verification_lock.json"
    if lp.exists():
        old = json.loads(lp.read_text())
        if old.get("opened_at") and not cfg["_dry"]:
            sys.exit(f"La verifica è già stata aperta il {old['opened_at']}: lo sviluppo non si congela di nuovo "
                     "(preregistrazione: la verifica si apre una volta sola).")
        if not a.force:
            print(f"already frozen: {lp}")
            return
    inp = _lock_inputs(cfg)
    missing = [k for k, v in inp.items() if v is None]
    if missing:
        sys.exit(f"cannot freeze, missing: {missing}")
    lock = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"), "inputs": inp, "opened_at": None, "dry_run": cfg["_dry"]}
    if lp.exists():
        lock["previous"] = json.loads(lp.read_text())
    _write_json(lp, lock)
    print(f"development frozen: {lp}")


def _check_lock(cfg, open_now=False):
    lp = out_dir(cfg) / "verification_lock.json"
    if not lp.exists():
        sys.exit("development is not frozen: run `freeze` first")
    lock = json.loads(lp.read_text())
    now = _lock_inputs(cfg)
    diff = [k for k in lock["inputs"] if lock["inputs"][k] != now.get(k)]
    if diff:
        sys.exit(f"files changed after the freeze: {diff}. The verification is opened once, with frozen decisions.")
    if open_now and not lock.get("opened_at"):
        lock["opened_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _write_json(lp, lock)
    return lock


def cmd_collect_verification(cfg, a):
    """Cityscapes val, each image altered with its verification family: the base and the whole library, with the
    7-class vocabulary (q, decisions) and the 19-class one (the 12 other classes, measure only)."""
    from mmhg import s2corr_bridge as B
    _require_e1(cfg, a)
    lock = _check_lock(cfg, open_now=True)
    if cfg["_dry"]:
        # dry run: four DEVELOPMENT images (V) stand in for Cityscapes val, which stays closed
        ids = split_ids(cfg, M.load_manifest(cfg["paths"]["manifest"]), "V")
        print("DRY-RUN: la verifica usa 4 immagini di V al posto di Cityscapes val, che resta chiusa")
    else:
        ids = json.loads(Path(cfg["paths"]["verification"]).read_text())["ids"]
    variant = cfg["verification"]["variant"]
    _variant_ok(variant, True)
    cands = [c["id"] for c in lib_entries(cfg)]
    vd = _pdir(cfg, "verification")
    names7 = source_names(cfg)
    with open(Path(cfg["paths"]["s2corr_repo"]) / cfg["vocabulary"]["full_json"]) as f:
        names19 = [str(n) for n in json.load(f)]
    lut19 = B.trainid_lut(names19)
    with (guard(cfg) if cfg["_dry"] else verify_guard(cfg)):
        model = load_model(cfg)
        bank, idx = _load_bank(cfg, model, cands)
        ctx = _Ctx(vd / f"context_verification_{variant.replace(':', '_')}.npz")
        load7 = lambda iid: B.load_pair_cs7_direct(cfg["paths"]["cityscapes_root"], iid)  # noqa: E731
        _collect_prereg(cfg, a, str(vd / "utilities7"), "verification", ids, variant, ["0"] + cands, bank, model, load7,
                        len(names7), ctx=ctx, tag="7 classi ")
        B.set_vocabulary(model, names19)
        load19 = lambda iid: B.load_pair_vocab(cfg["paths"]["cityscapes_root"], iid, lut19)  # noqa: E731
        _collect_prereg(cfg, a, str(vd / "utilities19"), "verification", ids, variant, ["0"] + cands, bank, model, load19,
                        len(names19), tag="19 classi ")
        B.set_vocabulary(model, names7)
    old_meta = json.loads((vd / "collect_meta.json").read_text()) if (vd / "collect_meta.json").exists() else {}
    ctx_s = (ctx.seconds / ctx.n_timed) if ctx.n_timed else old_meta.get("context_sec_per_image")
    _write_json(vd / "collect_meta.json", {"opened_at": lock["opened_at"], "n_images": len(ids), "variant": variant,
                                           "candidates": ["0"] + cands, "names19": names19,
                                           "candidate_hashes": {c: idx[c]["hash"] for c in cands},
                                           "context_sec_per_image": ctx_s, "dry_run": cfg["_dry"]})
    print(f"verification collected: {len(ids)} images x {len(cands) + 1} candidates x 2 vocabularies")


def cmd_final_report(cfg, a):
    """The preregistered comparisons on the verification, with the frozen selectors."""
    import pickle
    from mmhg import final as FN, selector as S
    from mmhg.utility import UtilityTable
    _require_e1(cfg, a)
    lock = _check_lock(cfg)
    if not lock.get("opened_at"):
        sys.exit("run collect_verification first")
    vd = out_dir(cfg) / "verification"
    sd = out_dir(cfg) / "selector"
    fd = _pdir(cfg, "final")
    sigs, smeta = _signatures_obj(cfg)
    with open(sd / "models.pkl", "rb") as f:
        pk = pickle.load(f)
    models, variants = pk["models"], pk["variants"]
    cands = ["0"] + [c["id"] for c in lib_entries(cfg)]
    variant = cfg["verification"]["variant"]
    view = _load_view(cfg, vd, "verification", variant, cands, source_names(cfg), verification=True,
                      prefix=str(vd / "utilities7"))
    ctx_v = _Ctx(vd / f"context_verification_{variant.replace(':', '_')}.npz")
    view = S.QueryView(view.ids, view.groups, view.cands, view.Q, view.fam, np.stack([ctx_v.d[i][0] for i in view.ids]),
                       np.stack([ctx_v.d[i][1] for i in view.ids]), view.CM)
    meta19 = json.loads((vd / "collect_meta.json").read_text())
    t19 = UtilityTable.load(str(vd / "utilities19"))
    imgs19, _, cc19, _, CM19 = t19.matrix("verification", variant)
    assert imgs19 == view.ids, "the two vocabularies must cover the same images"
    CM19 = CM19[:, [cc19.index(c) for c in cands]]
    names19 = meta19["names19"]
    seen = [names19.index(n) for n in source_names(cfg) if n in names19]
    unseen = [i for i in range(len(names19)) if i not in seen]
    cz = np.load(sd / "centroids.npz")
    centroids = {str(i): f for i, f in zip(cz["ids"], cz["feats"])}
    an = FN.Analysis(view, CM19, seen, unseen, cfg["final"], cfg["e1"]["help_eps_pts"],
                     200 if cfg["_dry"] else cfg["final"]["bootstrap"])
    per_seed_rep = {}
    seed_of = {e["id"]: int(e["seed"]) for e in lib_entries(cfg)}
    t_sel = 0.0
    for name, (fold, ads) in _settings(cfg).items():
        mdl = models[fold]
        choices, gains, taus = {}, {}, {}
        for var in variants:
            t1 = time.perf_counter()
            G = S.predicted_gains(mdl["variants"][var]["selector"], view, mdl["ctx"], sigs, var, ads)
            t_sel += time.perf_counter() - t1
            choices[var] = S.policy(G, mdl["variants"][var]["tau"])
            gains[var], taus[var] = G, mdl["variants"][var]["tau"]
            if name.startswith("fold_"):
                per_seed_rep.setdefault(name, {})[var] = FN.per_seed(view, ads, G, taus[var], seed_of)
        refs = {"base": np.zeros(len(view.ids), int)}
        if "best_fixed_V" in mdl["ref"]:
            bf = mdl["ref"]["best_fixed_V"]
            refs["best_fixed_V"] = np.full(len(view.ids), (["0"] + ads).index(bf), int)
        if "clip_centroid_thr" in mdl["ref"]:
            refs["clip_centroid"], _ = S.centroid_policy(view.feats, centroids, ads, mdl["ref"]["clip_centroid_thr"])
        an.add_setting(name, ads, choices, gains, taus, refs, kind="fold" if name.startswith("fold_") else name)
    folds = [f"fold_{f}" for f in TF.DEV_FAMILIES]
    main = "EJ_reg" if sigs.j_available else "E_reg"
    C = {}
    if sigs.j_available:
        C["Δ₁ (derivata): E regionale vs E+J regionale"] = an.contrast("E_reg", "EJ_reg", folds)
        C["Controllo: E a due intensità vs E+J regionale"] = an.contrast("E2a_reg", "EJ_reg", folds)
        C["Controllo: J scambiato vs E+J regionale"] = an.contrast("EJ_swapJ_reg", "EJ_reg", folds)
        C["Controllo: firma scambiata vs E+J regionale"] = an.contrast("EJ_swapSig_reg", "EJ_reg", folds)
        C["Δ₂ con J: E+J globale vs E+J regionale"] = an.contrast("EJ_glob", "EJ_reg", folds)
    C["Δ₂ (spazio): E globale vs E regionale"] = an.contrast("E_glob", "E_reg", folds)
    C["Controllo: partizione casuale vs E regionale"] = an.contrast("E_rand", "E_reg", folds)
    for ref in ("base", "best_fixed_V", "clip_centroid", "Dnorm"):
        C[f"Riferimento: {FN.VAR_LABEL.get(ref, ref)} vs {FN.VAR_LABEL[main]}"] = an.contrast(ref, main, folds)
    hyp = {}
    if sigs.j_available:
        d1 = C["Δ₁ (derivata): E regionale vs E+J regionale"]
        c1 = C["Controllo: J scambiato vs E+J regionale"]
        c2 = C["Controllo: E a due intensità vs E+J regionale"]
        ok = all(x is not None and x["outcome"] == "positivo" for x in (d1, c1, c2))
        hyp["derivata"] = {"verdict": "regge" if ok else ("smentita" if d1 and d1["outcome"] == "negativo" else "non regge"),
                           "why": f"Δ₁ {d1['outcome'] if d1 else 'n.d.'}; contro J scambiato {c1['outcome'] if c1 else 'n.d.'}; "
                                  f"contro E a due intensità {c2['outcome'] if c2 else 'n.d.'} (servono tre esiti positivi: un pareggio boccia J)."}
    else:
        dec = json.loads((out_dir(cfg) / "pilot" / "decision.json").read_text())
        hyp["derivata"] = {"verdict": "non messa alla prova", "why": f"il pilot ha tolto J ({dec['decision']})."}
    d2 = C["Δ₂ (spazio): E globale vs E regionale"]
    cr = C["Controllo: partizione casuale vs E regionale"]
    ok2 = all(x is not None and x["outcome"] == "positivo" for x in (d2, cr))
    hyp["spazio"] = {"verdict": "regge" if ok2 else ("smentita" if d2 and d2["outcome"] == "negativo" else "non regge"),
                     "why": f"Δ₂ {d2['outcome'] if d2 else 'n.d.'}; contro la partizione casuale {cr['outcome'] if cr else 'n.d.'} "
                            "(servono due esiti positivi)."}
    unseen_rep = {}
    for pol in dict.fromkeys([main, "E_reg"]):
        unseen_rep[f"esclusioni di sviluppo ({pol})"] = an.unseen(pol, folds)
        for s_ in ("jpeg", "haze", "full"):
            if s_ in an.settings:
                unseen_rep[f"{s_} ({pol})"] = an.unseen(pol, [s_])
    fp = {pol: an.pixel_fp(pol, folds, source_names(cfg)) for pol in dict.fromkeys([main, "E_reg", "best_fixed_V"])}
    sig_meta = json.loads((out_dir(cfg) / "signatures" / "readouts_meta.json").read_text())
    sb = json.loads((out_dir(cfg) / "signatures" / "budget.json").read_text()) if (out_dir(cfg) / "signatures" / "budget.json").exists() else {}
    vb = json.loads((vd / "collect_meta.json").read_text())
    rep = {"n_images": len(view.ids), "n_groups": len(set(view.groups)), "verification_opened_at": lock["opened_at"],
           "delta_pts": cfg["final"]["delta_pts"], "help_eps_pts": cfg["e1"]["help_eps_pts"], "main_variant": main,
           "j_note": None if sigs.j_available else "J non è stata calcolata: il pilot l'ha tolta, quindi si mette alla prova solo l'ipotesi «spazio».",
           "hypotheses": hyp, "contrasts": C, "settings": an.public(), "policy_order": variants + ["base", "best_fixed_V", "clip_centroid"],
           "per_seed": per_seed_rep, "unseen": unseen_rep, "pixel_fp": fp,
           "costs": {"n_probes": len(sig_meta["probe_ids"]), "n_forward": sig_meta["n_forward"], "n_backward": sig_meta["n_backward"],
                     "signatures_hours": sb.get("gpu_hours_total"),
                     "selector_ms_per_image": 1000 * t_sel / max(1, len(view.ids) * len(variants) * len(_settings(cfg))),
                     "context_sec_per_image": vb.get("context_sec_per_image")},
           "verification_meta": {k: vb[k] for k in ("n_images", "variant")}}
    FN.write(rep, str(fd / "report"), banner=banner(cfg))
    print("\n".join(f"{h}: {d['verdict']}" for h, d in hyp.items()))
    print(f"report: {fd / 'report.md'}")


def cmd_status(cfg, a):
    """What is done and what comes next, in the order of the preregistration (and the ./mmhg.sh stage of each step)."""
    od = Path(cfg["paths"]["out"])
    P_ = Path

    def jget(path, key):
        try:
            return json.loads(P_(path).read_text()).get(key)
        except (OSError, ValueError):
            return None

    idx_p = od / "adapters" / "index.json"
    idx = json.loads(idx_p.read_text()) if idx_p.exists() else {}
    checks = [
        ("dati", "manifest T/R/V/P", P_(cfg["paths"]["manifest"]).exists()),
        ("dati", "lista di verifica (Cityscapes val)", P_(cfg["paths"]["verification"]).exists()),
        ("dati", "etichette CS-7", P_(cfg["paths"]["cs7_labels"]).exists()),
        ("prova", "prova a secco di tutta la catena", (od / "dryrun" / "final" / "report.md").exists()),
        ("base", "base su T", P_(cfg["base"]["weights"]).exists()),
        ("regioni", "E0 superato con la base", bool(jget(od / "e0_report.json", "passed"))),
        ("regioni", "coppie (c, k)", (od / "regions" / "pairs.json").exists()),
        ("regioni", "regioni sulle sonde", (od / "regions" / "regions_P.json").exists()),
        ("pilota", "adattatore combo_s0", "combo_s0" in idx),
        ("pilota", "blocco del pilot", (od / "pilot" / "block_choice.json").exists()),
        ("pilota", "misure del pilot", (od / "pilot" / "measures.npz").exists()),
        ("pilota", "decisione del pilot", (od / "pilot" / "decision.json").exists()),
        ("margine", "controllo del margine (E1)", (od / "e1_clean.json").exists()),
        ("completo", "adattatori dell'esperimento completo", bool(idx) and all(c["id"] in idx for c in lib_entries(cfg))),
        ("completo", "firme", (od / "signatures" / "readouts.npz").exists()),
        ("completo", "utilità di sviluppo", (od / "full" / "collect_meta.json").exists()),
        ("completo", "centroidi CLIP", (od / "selector" / "centroids.npz").exists()),
        ("completo", "selettori", (od / "selector" / "models.pkl").exists()),
        ("completo", "test per blocco", (od / "blocktest" / "report.json").exists()),
        ("completo", "sviluppo congelato", (od / "verification_lock.json").exists()),
        ("verifica", "verifica raccolta", (od / "verification" / "collect_meta.json").exists()),
        ("verifica", "report finale", (od / "final" / "report.md").exists()),
    ]
    first = None
    for stage, name, ok in checks:
        print(f"[{'x' if ok else ' '}] {name:<40} ./mmhg.sh {stage}")
        if not ok and first is None:
            first = (stage, name)
    pd = jget(od / "pilot" / "decision.json", "decision")
    ed = jget(od / "e1_clean.json", "decision")
    if pd:
        print(f"    pilot: {pd}")
    if ed:
        print(f"    controllo del margine: {ed}")
    opened = jget(od / "verification_lock.json", "opened_at")
    if opened:
        print(f"    verifica aperta il {opened}")
    print(f"prossimo passo: {f'{first[1]} -> ./mmhg.sh {first[0]}' if first else 'niente, tutto fatto'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=[n[4:] for n in globals() if n.startswith("cmd_")])
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--weights", default=None, help='override base.weights ("" = head from scratch)')
    ap.add_argument("--only", default=None, help="train_adapters: comma-separated adapter ids")
    ap.add_argument("--ignore-e1", action="store_true", help="full experiment even if the margin check did not say CONTINUE")
    a = ap.parse_args()
    cfg = load_cfg(a.config, a)
    t0 = time.time()
    globals()[f"cmd_{a.step}"](cfg, a)
    print(f"[{a.step}{' dry-run' if cfg['_dry'] else ''}] done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
