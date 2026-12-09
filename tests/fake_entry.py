#!/usr/bin/env python
"""Stand-in for the venv's python in tests/run_mmhg_sh_fake.sh: runs ./mmhg.sh end to end on CPU with the fake
S²-Corr of tests/run_prereg_fake.py. `-c` calls go to the real interpreter; train_base_T.py saves the fake model as
the trained base (no Detectron2 here). Tests the shell flow only: numbers mean nothing."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) > 1 and sys.argv[1] == "-c":
    os.execv(sys.executable, [sys.executable] + sys.argv[1:])
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "tests"))
script = sys.argv[1]
sys.argv = sys.argv[1:]
if script.endswith("train_base_T.py"):
    import argparse
    import torch
    from mmhg.config import load_yaml
    from run_prereg_fake import fake_build_model
    ap = argparse.ArgumentParser()
    ap.add_argument("--config"); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--resume", action="store_true")
    a, _ = ap.parse_known_args()
    cfg = load_yaml(a.config)
    if a.dry_run:
        print("[fake] base dry-run: nothing to time on CPU")
    else:
        out = Path(cfg["base"]["train_drive_out"]); out.mkdir(parents=True, exist_ok=True)
        m = fake_build_model("", "", "")[0]
        with torch.no_grad():   # the official base fine-tunes part of the text encoder: a small, fixed change
            w = m.sem_seg_head.predictor.clip_model.text.in_proj_weight
            w.add_(0.05 * torch.linspace(-1, 1, w.numel()).reshape(w.shape))
        torch.save(m.state_dict(), out / "model_final.pth")
        print(f"[fake] base saved to {out / 'model_final.pth'}")
    sys.exit(0)
if script.endswith(("run.py", "pozzi.py")):
    from mmhg import s2corr_bridge as B
    from run_prereg_fake import fake_build_model
    B.build_model = fake_build_model
runpy.run_path(script, run_name="__main__")
