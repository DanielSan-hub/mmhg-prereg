#!/usr/bin/env python
"""Cityscapes for MMHG: train (development) and val (the preregistration's verification set).

From the two official zips (gtFine_trainvaltest.zip, leftImg8bit_trainvaltest.zip):
  python scripts/prepare_cityscapes.py --zips data/zips --out data/cityscapes
From a Cityscapes folder you already have (leftImg8bit/{train,val}, gtFine/{train,val}); nothing is written there:
  python scripts/prepare_cityscapes.py --source /path/to/cityscapes --out data/cityscapes

* zips: extracts only leftImg8bit/{train,val} and gtFine/{train,val} (labelIds + polygons) into --out and writes
  *_gtFine_labelTrainIds.png next to them;
  source: links --out/leftImg8bit to the source images and writes the trainId labels into --out/gtFine_19/{split};
* trainIds with the official 34 -> 19 table (cityscapesscripts.helpers.labels; identical hard-coded fallback),
  cross-checked on a few TRAIN images against cityscapesscripts' json2labelImg drawn from the polygons;
* checks 2975 images / 18 cities in train and 500 images / 3 cities in val.
Val is only converted and counted here: nothing about its content is computed or printed. The development steps
cannot open it (guard in scripts/run.py) until the verification step.
"""
import argparse
import json
import os
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

FALLBACK = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12,
            26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}
EXPECT = {"train": (2975, 18), "val": (500, 3)}


def build_lut():
    lut = np.full(256, 255, np.uint8)
    try:
        from cityscapesscripts.helpers.labels import labels
        table = {l.id: l.trainId for l in labels if l.id >= 0 and 0 <= l.trainId < 255}
        assert table == FALLBACK, "cityscapesscripts table differs from the standard 19-class mapping"
    except ImportError:
        table = FALLBACK
    for k, v in table.items():
        lut[k] = v
    return lut


def extract(zip_path, out_root, prefixes, suffixes):
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if name.startswith(prefixes) and name.endswith(suffixes) and not info.is_dir():
                dst = Path(out_root) / name
                if dst.exists() and dst.stat().st_size == info.file_size:
                    n += 1
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                with z.open(info) as src, open(tmp, "wb") as f:
                    while True:
                        b = src.read(1 << 22)
                        if not b:
                            break
                        f.write(b)
                os.replace(tmp, dst)
                n += 1
    return n


def write_trainids(label_dir: Path, out_dir: Path, lut) -> int:
    """*_gtFine_labelIds.png under label_dir -> *_gtFine_labelTrainIds.png under out_dir (same city folders)."""
    n = 0
    for p in sorted(label_dir.rglob("*_gtFine_labelIds.png")):
        dst = out_dir / p.relative_to(label_dir).parent / p.name.replace("_gtFine_labelIds.png", "_gtFine_labelTrainIds.png")
        if dst.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part.png")
        Image.fromarray(lut[np.array(Image.open(p), dtype=np.uint8)]).save(tmp)
        os.replace(tmp, dst)
        n += 1
    return n


def count(img_dir: Path, lab_dir: Path):
    imgs = sorted(img_dir.rglob("*_leftImg8bit.png"))
    tids = sorted(lab_dir.rglob("*_gtFine_labelTrainIds.png"))
    si = {p.name.replace("_leftImg8bit.png", "") for p in imgs}
    st = {p.name.replace("_gtFine_labelTrainIds.png", "") for p in tids}
    return {"images": len(imgs), "trainId_labels": len(tids), "cities": len({p.parent.name for p in imgs}),
            "images_without_label": len(si - st)}


def polygon_crosscheck(lab_dir: Path, tid_dir: Path, n: int, tmp_png: Path) -> str:
    """LUT(labelIds) against json2labelImg(trainIds) drawn from the polygons, on n TRAIN images."""
    try:
        from cityscapesscripts.preparation.json2labelImg import json2labelImg
    except ImportError:
        return "skipped (cityscapesscripts not installed)"
    labs = sorted(lab_dir.rglob("*_gtFine_labelIds.png"))
    pick = np.random.default_rng(0).choice(len(labs), size=min(n, len(labs)), replace=False)
    bad = []
    for i in pick:
        js = str(labs[i]).replace("_gtFine_labelIds.png", "_gtFine_polygons.json")
        if not os.path.exists(js):
            return "skipped (no polygon files)"
        json2labelImg(js, str(tmp_png), "trainIds")
        ref = np.array(Image.open(tmp_png))
        ours = np.array(Image.open(tid_dir / labs[i].relative_to(lab_dir).parent /
                                   labs[i].name.replace("_labelIds.png", "_labelTrainIds.png")))
        if not np.array_equal(ref, ours):
            bad.append(labs[i].name)
    tmp_png.unlink(missing_ok=True)
    if bad:
        raise SystemExit(f"the 34->19 table differs from the polygons on {len(bad)}/{len(pick)} images ({bad[:3]}): stop")
    return f"{len(pick)} images identical"


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--zips", help="folder with gtFine_trainvaltest.zip and leftImg8bit_trainvaltest.zip")
    src.add_argument("--source", help="existing Cityscapes folder (leftImg8bit/, gtFine/ with labelIds)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--verify-polygons", type=int, default=10)
    ap.add_argument("--expect", default="train=2975/18,val=500/3", help="images/cities per split (tests only)")
    a = ap.parse_args()
    for part in a.expect.split(","):
        k, v = part.split("=")
        EXPECT[k] = tuple(int(x) for x in v.split("/"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lut = build_lut()
    report = {}
    if a.zips:
        z = Path(a.zips)
        n_img = extract(z / "leftImg8bit_trainvaltest.zip", out, ("leftImg8bit/train/", "leftImg8bit/val/"), ("_leftImg8bit.png",))
        n_lab = extract(z / "gtFine_trainvaltest.zip", out, ("gtFine/train/", "gtFine/val/"),
                        ("_gtFine_labelIds.png", "_gtFine_polygons.json"))
        print(f"extracted {n_img} images, {n_lab} label/polygon files")
        lab_root, tid_root = out / "gtFine", out / "gtFine"
    else:
        s = Path(a.source).resolve()
        if not (s / "leftImg8bit" / "train").is_dir() or not (s / "gtFine" / "train").is_dir():
            raise SystemExit(f"{s} must contain leftImg8bit/train and gtFine/train (and the val folders)")
        link = out / "leftImg8bit"
        if link.is_symlink() or link.exists():
            if link.resolve() != (s / "leftImg8bit"):
                raise SystemExit(f"{link} already exists and does not point to {s / 'leftImg8bit'}")
        else:
            link.symlink_to(s / "leftImg8bit", target_is_directory=True)
        lab_root, tid_root = s / "gtFine", out / "gtFine_19"
    for split in ("train", "val"):
        n_new = write_trainids(lab_root / split, tid_root / split, lut)
        r = count(out / "leftImg8bit" / split, tid_root / split)
        r["new_trainId_labels"] = n_new
        report[split] = r
        exp_n, exp_c = EXPECT[split]
        ok = r["images"] == exp_n and r["cities"] == exp_c and r["images_without_label"] == 0 and r["trainId_labels"] == exp_n
        print(f"{split}: {r['images']} images, {r['cities']} cities, {r['images_without_label']} without label"
              f"{'' if ok else f'  <-- expected {exp_n} images / {exp_c} cities'}")
        if not ok:
            raise SystemExit(f"unexpected Cityscapes {split} content: {r}")
    report["polygon_crosscheck_train"] = polygon_crosscheck(lab_root / "train", tid_root / "train", a.verify_polygons,
                                                            out / "_poly_check.png")
    print("polygon cross-check (train):", report["polygon_crosscheck_train"])
    report["layout"] = "zips" if a.zips else f"source {a.source} (labels in gtFine_19)"
    (out / "prepare_report.json").write_text(json.dumps(report, indent=1))
    print(f"Cityscapes ready in {out}")


if __name__ == "__main__":
    main()
