#!/usr/bin/env python
"""Stand-in for the venv's python in tests/run_visibilita_sh_fake.sh: runs scripts/visibilita.py with the fake
S²-Corr of tests/fake_s2corr.py instead of the real models (no Detectron2 here). Tests the shell flow only: the
numbers mean nothing."""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if len(sys.argv) > 1 and sys.argv[1] == "-c":
    os.execv(sys.executable, [sys.executable] + sys.argv[1:])
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
script = sys.argv[1]
sys.argv = sys.argv[1:]
from mmhg import visibility_model as VM  # noqa: E402
import test_visibility as TV  # noqa: E402

TV.fake_builders(VM)
runpy.run_path(script, run_name="__main__")
