#!/usr/bin/env python
"""Zip of the reports to send back: markdown, json, csv, figures, small npz and the logs.
No Cityscapes image (the region previews stay out), no weights, nothing above 50 MB.

  python scripts/pack_report.py <MMHG_HOME>
"""
import sys
import time
import zipfile
from pathlib import Path

home = Path(sys.argv[1])
z = home / f"mmhg_report_{time.strftime('%Y%m%d_%H%M')}.zip"
KEEP = {".md", ".json", ".csv", ".png", ".npz", ".log", ".txt"}
roots = [home / "runs" / "prereg_v1", home / "logs", home / "manifests", home / "base_T", home / "base_T_local"]
n, skipped = 0, []
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as out:
    for f in [home / "environment.json"] + [p for r in roots if r.exists() for p in sorted(r.rglob("*"))]:
        if not f.is_file() or f.suffix not in KEEP or "preview" in f.parts or "partial" in f.parts:
            continue
        if f.stat().st_size > 50 * 2 ** 20:
            skipped.append(str(f.relative_to(home)))
            continue
        out.write(f, arcname=str(f.relative_to(home)))
        n += 1
print(f"{z} ({n} file, {z.stat().st_size / 2 ** 20:.1f} MB)")
if skipped:
    print("lasciati fuori perché sopra 50 MB:", ", ".join(skipped))
