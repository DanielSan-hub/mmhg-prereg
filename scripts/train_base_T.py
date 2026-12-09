#!/usr/bin/env python
"""Train the common S²-Corr base on split T only (controlled analysis, plan §4-5).

Official recipe (train_net.Trainer, same YAML, 20k iterations, batch 4) with:
  * dataset `mmhg_cs7_T` from the frozen manifest, labels remapped to 0..6;
  * final evaluation on `mmhg_cs7_V` (7-class source validation; reported, never
    used for selection);
  * SEED 0 (the official runs leave detectron2's random seed): traceability only;
  * full checkpoints written locally every --sync-period iterations; each one is
    also copied to --drive-out as a *slim* resumable checkpoint: every tensor that
    is not a frozen parameter + the complete detectron2 trainer state (iteration,
    optimizer, LR scheduler) + a sha256 of the frozen parameters, which come from
    the EVA weights and must be identical in the run that resumes. A Colab
    disconnection costs at most one period;
  * at the end a model-only model_final.pth (no optimizer) is written to Drive.
The official full-CS-7 checkpoint is NOT a substitute for this base: it saw R/V.

  python scripts/train_base_T.py --config configs/prereg.yaml --resume
  python scripts/train_base_T.py --config configs/prereg.yaml --dry-run   # 30 iterations: timing + memory
(./mmhg.sh base runs the first one; `train_drive_out` is a plain folder here, the name comes from Colab.)
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mmhg import manifest as M  # noqa: E402
from mmhg import s2corr_bridge as B  # noqa: E402
from mmhg.config import load_yaml  # noqa: E402

WARMUP_ITERS = 9          # iterations excluded from the timing (cudnn autotune, first allocations, workers)


def atomic_copy(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def frozen_fingerprint(state_dict, keys) -> str:
    """sha256 over (name, shape, dtype, values) of the frozen parameters."""
    h = hashlib.sha256()
    for k in sorted(keys):
        t = state_dict[k].detach().to("cpu").contiguous()
        h.update(f"{k}|{tuple(t.shape)}|{t.dtype}".encode())
        h.update(np.ascontiguousarray(t.float().numpy()))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="few iterations, 8 V images, no Drive copy")
    ap.add_argument("--dry-run-iters", type=int, default=30)
    ap.add_argument("--sync-period", type=int, default=5000, help="local checkpoint + Drive slim copy period")
    ap.add_argument("--force", action="store_true", help="train even if model_final.pth is already on Drive")
    ap.add_argument("opts", nargs=argparse.REMAINDER, help="extra detectron2 options")
    a = ap.parse_args()
    cfgm = load_yaml(a.config)
    P, base = cfgm["paths"], cfgm["base"]
    repo = P["s2corr_repo"]
    local_out = Path(base["train_local_out"]) / ("dryrun" if a.dry_run else "")
    drive_out = None if a.dry_run else Path(base["train_drive_out"])
    if drive_out is not None and (drive_out / "model_final.pth").exists() and not a.force:
        print(f"{drive_out / 'model_final.pth'} already exists: nothing to do (--force retrains)")
        return
    m = M.load_manifest(P["manifest"])
    class_json = cfgm["vocabulary"]["source_json"]

    B.add_repo_to_path(repo)
    os.chdir(repo)                       # class json paths in the YAML are relative to the repo
    import torch
    import train_net
    from detectron2.engine import default_argument_parser, hooks

    full_iters = int(yaml.safe_load(open(base["config"])).get("SOLVER", {}).get("MAX_ITER", 20000))
    B.register_manifest_split("mmhg_cs7_T", m, "T", P["cityscapes_root"], P["cs7_labels"], class_json)
    v_ids = m["splits"]["V"][:8] if a.dry_run else m["splits"]["V"]
    B.register_manifest_split("mmhg_cs7_V", {"splits": {"V": v_ids}}, "V", P["cityscapes_root"], P["cs7_labels"], class_json)

    opts = ["OUTPUT_DIR", str(local_out), "SEED", "0",
            "DATASETS.TRAIN", '("mmhg_cs7_T",)', "DATASETS.TEST", '("mmhg_cs7_V",)',
            "TEST.EVAL_PERIOD", "0",
            "MODEL.SEM_SEG_HEAD.CACHE_DIR", base["eva_weights"],
            "MODEL.SEM_SEG_HEAD.TRAIN_CLASS_JSON", class_json,
            "MODEL.SEM_SEG_HEAD.TEST_CLASS_JSON", class_json,
            "DATALOADER.NUM_WORKERS", str(max(1, min(8, (os.cpu_count() or 2) - 1)))]
    if a.dry_run:
        opts += ["SOLVER.MAX_ITER", str(a.dry_run_iters), "SOLVER.CHECKPOINT_PERIOD", "1000000"]
    else:
        opts += ["SOLVER.CHECKPOINT_PERIOD", str(a.sync_period)]   # Drive copies always follow a fresh local checkpoint
    opts += list(base.get("train_opts", [])) + list(a.opts)
    args = default_argument_parser().parse_args(["--config-file", base["config"], *(["--resume"] if a.resume else []), *opts])
    cfg = train_net.setup(args)
    torch.set_float32_matmul_precision("high")
    trainer = train_net.Trainer(cfg)
    model = trainer.model
    frozen = sorted(n for n, p in model.named_parameters() if not p.requires_grad)

    class DriveSync(hooks.HookBase):
        """After each periodic local checkpoint, write a slim resumable copy to Drive."""

        def __init__(self, period):
            self.period = period

        def after_step(self):
            it = self.trainer.iter
            if drive_out is not None and (it + 1) % self.period == 0 and it + 1 < self.trainer.max_iter:
                self.sync()

        def sync(self):
            last = local_out / "last_checkpoint"
            if not last.exists():
                return
            ck = torch.load(local_out / last.read_text().strip(), map_location="cpu")
            if "trainer" not in ck:
                raise RuntimeError("local checkpoint has no trainer state: a Drive copy would not be resumable")
            fz = set(frozen)
            slim = {"model_partial": {k: v for k, v in ck["model"].items() if k not in fz},
                    "trainer": ck["trainer"], "iteration": ck.get("iteration"),
                    "frozen_sha256": frozen_fingerprint(ck["model"], frozen),
                    "manifest_hash": m["manifest_hash"], "max_iter": self.trainer.max_iter}
            drive_out.mkdir(parents=True, exist_ok=True)
            tmp = drive_out / "slim_latest.pth.tmp"
            torch.save(slim, tmp)
            os.replace(tmp, drive_out / "slim_latest.pth")
            for f in ("metrics.json", "log.txt"):
                if (local_out / f).exists():
                    atomic_copy(local_out / f, drive_out / f)
            print(f"[DriveSync] iteration {slim['iteration']} -> {drive_out / 'slim_latest.pth'}", flush=True)

    class TimeProbe(hooks.HookBase):
        """Wall-clock marks: training speed after warm-up, then the final evaluation (EvalHook.after_train)."""

        def __init__(self):
            self.t = {}
            self.t_after_train = None
            self.peak = self.peak_reserved = 0  # running max: Detectron2's metric writer resets the CUDA peaks

        def after_step(self):
            if torch.cuda.is_available():
                self.peak = max(self.peak, torch.cuda.max_memory_allocated())
                self.peak_reserved = max(self.peak_reserved, torch.cuda.max_memory_reserved())
            it, s = self.trainer.iter, self.trainer.start_iter
            if it - s == WARMUP_ITERS or it == self.trainer.max_iter - 1 or (it % 1000 == 0 and it - s > WARMUP_ITERS):
                self.t[it] = time.perf_counter()

        def after_train(self):          # registered after EvalHook: runs once the final evaluation is done
            self.t_after_train = time.perf_counter()

    probe = TimeProbe()
    trainer.register_hooks([DriveSync(a.sync_period), probe])

    # new Colab VM: rebuild a local checkpoint from the Drive slim copy
    if a.resume and drive_out is not None and not (local_out / "last_checkpoint").exists() \
            and (drive_out / "slim_latest.pth").exists():
        slim = torch.load(drive_out / "slim_latest.pth", map_location="cpu")
        if slim.get("manifest_hash") != m["manifest_hash"]:
            sys.exit("Drive checkpoint belongs to a different manifest")
        sd = model.state_dict()
        unknown = [k for k in slim["model_partial"] if k not in sd]
        if unknown:
            sys.exit(f"slim checkpoint keys not in model: {unknown[:3]}")
        if frozen_fingerprint(sd, frozen) != slim["frozen_sha256"]:
            sys.exit("frozen parameters differ from the run that wrote the Drive checkpoint (EVA weights or code changed)")
        sd = {k: v.detach().cpu() for k, v in sd.items()}
        sd.update(slim["model_partial"])
        local_out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": sd, "trainer": slim["trainer"], "iteration": slim["iteration"]},
                   local_out / "model_resume.pth")
        (local_out / "last_checkpoint").write_text("model_resume.pth")
        print(f"restored iteration {slim['iteration']} from Drive", flush=True)

    trainer.resume_or_load(resume=a.resume)
    print(f"manifest {m['manifest_hash'][:12]} | T images {len(m['splits']['T'])} | start iter {trainer.start_iter} "
          f"| max iter {trainer.max_iter} | trainable params {sum(p.numel() for p in model.parameters() if p.requires_grad)}",
          flush=True)
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    trainer.train()
    wall = time.time() - t0
    ts = sorted(probe.t.items())
    sec_per_iter = (ts[-1][1] - ts[0][1]) / max(1, ts[-1][0] - ts[0][0]) if len(ts) >= 2 else None
    eval_s = probe.t_after_train - ts[-1][1] if (probe.t_after_train and ts) else None
    gpu_total = torch.cuda.get_device_properties(0).total_memory / 2 ** 20 if torch.cuda.is_available() else None
    summary = {"dry_run": a.dry_run, "manifest_hash": m["manifest_hash"], "iterations": trainer.max_iter,
               "start_iter": trainer.start_iter, "wall_seconds_incl_final_eval": wall, "sec_per_iter": sec_per_iter,
               "timed_iterations": (ts[-1][0] - ts[0][0]) if len(ts) >= 2 else 0,
               "full_iterations": full_iters,
               "est_hours_full_training": sec_per_iter * full_iters / 3600 if sec_per_iter else None,
               "final_eval_seconds": eval_s, "final_eval_images": len(v_ids),
               "est_hours_final_eval_full_V": (eval_s / len(v_ids) * len(m["splits"]["V"]) / 3600) if eval_s else None,
               "peak_mem_mb": max(probe.peak, torch.cuda.max_memory_allocated()) / 2 ** 20
               if torch.cuda.is_available() else None,
               "peak_reserved_mb": max(probe.peak_reserved, torch.cuda.max_memory_reserved()) / 2 ** 20
               if torch.cuda.is_available() else None,
               "gpu_total_mb": gpu_total,
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "final_eval_V": getattr(trainer, "_last_eval_results", None), "output_dir": str(local_out)}
    (local_out / "base_T_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(summary, indent=1, default=str))
    if drive_out is not None:
        ck = torch.load(local_out / "model_final.pth", map_location="cpu")
        drive_out.mkdir(parents=True, exist_ok=True)
        tmp = drive_out / "model_final.pth.tmp"
        torch.save({"model": ck["model"], "iteration": ck.get("iteration"), "manifest_hash": m["manifest_hash"]}, tmp)
        os.replace(tmp, drive_out / "model_final.pth")
        atomic_copy(local_out / "base_T_summary.json", drive_out / "base_T_summary.json")
        for f in ("metrics.json", "log.txt", "config.yaml"):
            if (local_out / f).exists():
                atomic_copy(local_out / f, drive_out / f)
        if (drive_out / "slim_latest.pth").exists():
            os.remove(drive_out / "slim_latest.pth")     # no longer needed once the final model is on Drive
        print(f"wrote model-only model_final.pth to {drive_out}")


if __name__ == "__main__":
    main()
