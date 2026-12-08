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
  cross-checked on a few TRAIN images against cityscapesscripts' json2labelImg drawn from the polygons (inside
  regions only: the two drawings differ on region borders, see polygon_crosscheck);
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


R_INSIDE = 2      # px: a pixel is inside a region when its (2R+1) x (2R+1) window has a single label in both drawings
MIN_PX = 1000     # inside pixels a labelId needs, over the checked images, to enter the table check
MAX_INSIDE = 0.01 # mean share of differing pixels inside regions above which the files look wrong, not redrawn


def _inside(lab: np.ndarray, r: int = R_INSIDE) -> np.ndarray:
    """True where the (2r+1) x (2r+1) window around the pixel holds one label only (image edge excluded)."""
    h, w = lab.shape
    c = lab[r:h - r, r:w - r]
    m = np.ones(c.shape, bool)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy or dx:
                m &= lab[r + dy:h - r + dy, r + dx:w - r + dx] == c
    out = np.zeros((h, w), bool)
    out[r:h - r, r:w - r] = m
    return out


def polygon_crosscheck(lab_dir: Path, tid_dir: Path, n: int, tmp_png: Path, lut) -> dict:
    """The 34 -> 19 table against cityscapesscripts, on n TRAIN images.

    1. Exact: each written trainId file equals the table applied to the official *_gtFine_labelIds.png.
    2. Table: the official labelIds against the trainIds that cityscapesscripts' json2labelImg draws from
       *_gtFine_polygons.json. The two drawings are NOT pixel-identical: the official PNGs were drawn years ago, and
       Pillow versions fill polygon borders differently (a few pixels per polygon; Pillow 8.3.2 and 11.3.0 already
       differ). So the comparison is made inside regions, at least R_INSIDE px from any label change in both drawings:
       for each labelId with MIN_PX pixels there, the trainId the polygons give most often must be the table's.
       Pixels that differ on borders are only counted. A mean share of differing pixels inside regions above
       MAX_INSIDE means the files themselves do not match (damaged or paired wrongly): stop.
    """
    try:
        from cityscapesscripts.preparation.json2labelImg import json2labelImg
    except ImportError:
        return {"status": "skipped (cityscapesscripts not installed)"}
    labs = sorted(lab_dir.rglob("*_gtFine_labelIds.png"))
    pick = np.random.default_rng(0).choice(len(labs), size=min(n, len(labs)), replace=False)
    hist = np.zeros((256, 256), np.int64)  # official labelId x trainId drawn from the polygons, inside regions
    per_image, damaged = [], []
    for i in pick:
        js = str(labs[i]).replace("_gtFine_labelIds.png", "_gtFine_polygons.json")
        if not os.path.exists(js):
            return {"status": "skipped (no polygon files)"}
        ids = np.array(Image.open(labs[i]), dtype=np.uint8)
        ours = np.array(Image.open(tid_dir / labs[i].relative_to(lab_dir).parent /
                                   labs[i].name.replace("_labelIds.png", "_labelTrainIds.png")))
        if not np.array_equal(ours, lut[ids]):
            damaged.append(labs[i].name)
            continue
        json2labelImg(js, str(tmp_png), "trainIds")
        ref = np.array(Image.open(tmp_png))
        if ref.shape != ids.shape:
            raise SystemExit(f"{labs[i].name}: polygons drawn at {ref.shape}, labels are {ids.shape}: stop")
        inside = _inside(ids) & _inside(ref)
        diff = ours != ref
        hist += np.bincount(ids[inside].astype(np.int64) * 256 + ref[inside], minlength=256 * 256).reshape(256, 256)
        n_diff = int(diff.sum())
        per_image.append({"image": labs[i].name, "differing_share": round(float(diff.mean()), 6),
                          "differing_share_inside": round(float(diff[inside].mean()), 6) if inside.any() else None,
                          "share_of_differences_on_borders": round(1 - float((diff & inside).sum()) / n_diff, 6)
                          if n_diff else None})
    tmp_png.unlink(missing_ok=True)
    if damaged:
        raise SystemExit(f"the written trainId files differ from the 34->19 table applied to labelIds on "
                         f"{len(damaged)}/{len(pick)} images ({damaged[:3]}): delete gtFine*/**/*_labelTrainIds.png "
                         f"and rerun: stop")
    table, wrong = {}, []
    for lid in range(34):
        tot = int(hist[lid].sum())
        if tot < MIN_PX:
            continue
        top = int(hist[lid].argmax())
        share = float(hist[lid, lut[lid]]) / tot
        table[lid] = {"table": int(lut[lid]), "polygons_most_often": top, "agreement": round(share, 6),
                      "pixels": tot}
        if top != lut[lid]:
            wrong.append(lid)
    # differing pixels inside regions, leaving out the labelIds the table gets wrong: a wrong table entry makes all
    # pixels of one labelId differ; labels that do not belong to their polygons make pixels of every labelId differ
    agree = hist[np.arange(256), lut[np.arange(256)]]
    keep = np.ones(256, bool); keep[wrong] = False
    other = float(1 - agree[keep].sum() / max(int(hist[keep].sum()), 1))
    inside_mean = float(np.mean([r["differing_share_inside"] or 0.0 for r in per_image]))
    res = {"status": "ok", "images": len(pick), "labelIds_checked": len(table),
           "min_agreement_inside": round(min(v["agreement"] for v in table.values()), 6) if table else None,
           "differing_share_median": round(float(np.median([r["differing_share"] for r in per_image])), 6),
           "differing_share_max": round(max(r["differing_share"] for r in per_image), 6),
           "differing_share_inside_mean": round(inside_mean, 6),
           "share_of_differences_on_borders_min": min((r["share_of_differences_on_borders"] for r in per_image
                                                       if r["share_of_differences_on_borders"] is not None),
                                                      default=None),
           "differing_share_inside_other_labelIds": round(other, 6),
           "r_inside_px": R_INSIDE, "min_px": MIN_PX, "per_labelId": table, "per_image": per_image}
    if other > MAX_INSIDE:
        raise SystemExit(f"labels and polygons differ on {other:.2%} of the pixels inside regions (more than "
                         f"{MAX_INSIDE:.0%}): the label files do not match their polygons, this is not a drawing "
                         f"difference. Per image: " + json.dumps(per_image) + ": stop")
    if wrong:
        raise SystemExit("the 34->19 table disagrees with the polygons inside regions: " + "; ".join(
            f"labelId {lid}: table {table[lid]['table']}, polygons {table[lid]['polygons_most_often']} "
            f"({table[lid]['agreement']:.1%} agreement)" for lid in wrong) + ": stop")
    if not table:
        raise SystemExit("no labelId has enough pixels inside regions to check the table: stop")
    return res


def _crosscheck_line(r: dict) -> str:
    if r["status"] != "ok":
        return r["status"]
    b = r["share_of_differences_on_borders_min"]
    return (f"table OK on {r['images']} images ({r['labelIds_checked']} labelIds, agreement inside regions "
            f">= {r['min_agreement_inside']:.2%}); the polygons redrawn differ from the official labels on "
            f"{r['differing_share_median']:.2%} of the pixels (median, max {r['differing_share_max']:.2%})"
            + (f", at least {b:.1%} of them on region borders" if b is not None else ""))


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
                                                            out / "_poly_check.png", lut)
    print("polygon cross-check (train):", _crosscheck_line(report["polygon_crosscheck_train"]))
    report["layout"] = "zips" if a.zips else f"source {a.source} (labels in gtFine_19)"
    (out / "prepare_report.json").write_text(json.dumps(report, indent=1))
    print(f"Cityscapes ready in {out}")


if __name__ == "__main__":
    main()
