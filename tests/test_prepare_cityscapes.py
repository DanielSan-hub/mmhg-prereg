"""scripts/prepare_cityscapes.py on fake Cityscapes zips, with cityscapesscripts installed (the polygon check runs).

    python tests/test_prepare_cityscapes.py [/tmp/prep_cs_test]

The fake *_gtFine_labelIds.png are drawn from the same polygons as *_gtFine_polygons.json, but with the vertices
moved by less than half a pixel: like the official PNGs, which were drawn years ago by another Pillow, they differ
from what json2labelImg draws today on region borders only. Checks:
  1. the script passes, and the report shows that an exact pixel comparison would have failed;
  2. a wrong 34 -> 19 table stops it;
  3. a damaged trainId file stops it;
  4. labels paired with the wrong polygons stop it.
"""
import importlib.util
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
H, W = 256, 512

try:
    from cityscapesscripts.helpers.labels import name2label
except ImportError:
    sys.exit("this test needs cityscapesscripts (pip install cityscapesscripts==2.2.4)")

spec = importlib.util.spec_from_file_location("prep", ROOT / "scripts" / "prepare_cityscapes.py")
prep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prep)


def rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def scene(rng):
    """Objects back to front, integer vertices as in Cityscapes."""
    o = []
    sky_y = int(rng.integers(60, 90))
    o.append(("sky", [[0, 0], [W - 1, 0], [W - 1, sky_y + 10], [W // 2, sky_y], [0, sky_y + 5]]))
    for _ in range(3):
        x = int(rng.integers(0, W - 120)); w = int(rng.integers(60, 120)); t = int(rng.integers(20, sky_y))
        o.append(("building", rect(x, t, x + w, 150)))
    o.append(("vegetation", [[300, 90], [380, 70], [450, 100], [420, 150], [310, 150]]))
    o.append(("road", [[0, 150], [W - 1, 150], [W - 1, H - 1], [0, H - 1]]))
    o.append(("sidewalk", [[0, 150], [80, 150], [20, 200], [0, 200]]))
    o.append(("static", rect(440, 140, 470, 160)))
    for _ in range(3):
        x = int(rng.integers(20, W - 20)); w = int(rng.integers(2, 5))
        o.append(("pole", rect(x, 60, x + w, 160)))
    o.append(("polegroup", rect(200, 70, 206, 150)))
    o.append(("traffic sign", rect(100, 80, 115, 95)))
    o.append(("bus", rect(250, 120, 330, 170), True))  # deleted: drawn by nobody
    for _ in range(2):
        x = int(rng.integers(40, W - 120)); y = int(rng.integers(150, 190))
        o.append(("car", [[x, y], [x + 90, y], [x + 95, y + 30], [x - 5, y + 30]]))
        o.append(("license plate", rect(x + 35, y + 20, x + 55, y + 27)))
    o.append(("cargroup", rect(380, 150, 470, 175)))
    for _ in range(2):
        x = int(rng.integers(100, W - 100))
        o.append(("person", [[x, 120], [x + 12, 120], [x + 14, 185], [x - 2, 185]]))
    o.append(("persongroup", rect(60, 130, 90, 180)))
    o.append(("ego vehicle", [[0, 235], [W - 1, 228], [W - 1, H - 1], [0, H - 1]]))
    return o


def to_json(objs):
    return {"imgHeight": H, "imgWidth": W,
            "objects": [{"label": t[0], "polygon": t[1], "deleted": int(len(t) > 2 and t[2])} for t in objs]}


def draw_official(objs, rng):
    """labelIds as another drawing tool would give them: same polygons, vertices moved by < 0.5 px."""
    im = Image.new("L", (W, H), name2label["unlabeled"].id)
    d = ImageDraw.Draw(im)
    for t in objs:
        lab, poly = t[0], t[1]
        if len(t) > 2 and t[2]:
            continue
        if lab not in name2label and lab.endswith("group"):
            lab = lab[:-len("group")]
        if name2label[lab].id < 0:
            continue
        jit = [(x + float(rng.uniform(-0.45, 0.45)), y + float(rng.uniform(-0.45, 0.45))) for x, y in poly]
        d.polygon(jit, fill=name2label[lab].id)
    return im


def png_bytes(im):
    b = io.BytesIO(); im.save(b, format="PNG"); return b.getvalue()


def make_zips(z: Path, cities: dict):
    rng = np.random.default_rng(1)
    z.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z / "gtFine_trainvaltest.zip", "w") as g, \
            zipfile.ZipFile(z / "leftImg8bit_trainvaltest.zip", "w") as li:
        for split, cs in cities.items():
            for city, n in cs.items():
                for k in range(n):
                    stem = f"{city}_000000_{k:06d}"
                    objs = scene(rng)
                    g.writestr(f"gtFine/{split}/{city}/{stem}_gtFine_polygons.json", json.dumps(to_json(objs)))
                    g.writestr(f"gtFine/{split}/{city}/{stem}_gtFine_labelIds.png", png_bytes(draw_official(objs, rng)))
                    img = (rng.random((H // 8, W // 8, 3)) * 255).astype(np.uint8)
                    li.writestr(f"leftImg8bit/{split}/{city}/{stem}_leftImg8bit.png",
                                png_bytes(Image.fromarray(img).resize((W, H))))


def expect_stop(fn, words):
    try:
        fn()
    except SystemExit as e:
        msg = str(e)
        assert words in msg, f"stopped, but not with {words!r}: {msg}"
        print(f"  stops as expected: {msg[:150]}...")
        return
    raise AssertionError(f"did not stop (expected {words!r})")


def main():
    base = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/prep_cs_test")
    shutil.rmtree(base, ignore_errors=True)
    make_zips(base / "zips", {"train": {"aachen": 4, "bochum": 4, "bremen": 4}, "val": {"lindau": 2}})
    out = base / "cityscapes"

    print("1. fake zips, labels drawn by another tool")
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "prepare_cityscapes.py"), "--zips", str(base / "zips"),
                        "--out", str(out), "--expect", "train=12/3,val=2/1"], capture_output=True, text=True)
    print("  " + r.stdout.strip().replace("\n", "\n  "))
    assert r.returncode == 0, r.stderr
    rep = json.loads((out / "prepare_report.json").read_text())["polygon_crosscheck_train"]
    assert rep["status"] == "ok" and rep["images"] == 10, rep
    assert rep["differing_share_max"] > 0, "the fake labels should differ from the polygons on borders"
    assert rep["differing_share_inside_mean"] == 0, rep["differing_share_inside_mean"]
    assert rep["share_of_differences_on_borders_min"] == 1.0, rep["share_of_differences_on_borders_min"]
    assert rep["min_agreement_inside"] == 1.0 and rep["labelIds_checked"] >= 8, rep
    n_exact = sum(r_["differing_share"] > 0 for r_ in rep["per_image"])
    print(f"  an exact pixel comparison (the old check) would have stopped on {n_exact}/{rep['images']} images")
    assert n_exact > 0

    lab, tid = out / "gtFine" / "train", out / "gtFine" / "train"
    tmp = base / "_poly.png"
    good = prep.build_lut()

    print("2. wrong table (car -> bus)")
    bad = good.copy(); bad[26] = 15
    wrong = base / "wrong_table"
    prep.write_trainids(lab, wrong, bad)
    expect_stop(lambda: prep.polygon_crosscheck(lab, wrong, 10, tmp, bad), "table disagrees")

    print("3. damaged trainId file")
    damaged = base / "damaged"
    shutil.copytree(tid, damaged)
    f = sorted(damaged.rglob("*_gtFine_labelTrainIds.png"))
    for p in f:
        Image.fromarray(np.zeros((H, W), np.uint8)).save(p)
    expect_stop(lambda: prep.polygon_crosscheck(lab, damaged, 10, tmp, good), "written trainId files differ")

    print("4. labels paired with the wrong polygons")
    swapped = base / "swapped"
    shutil.copytree(lab, swapped)
    files = sorted(swapped.rglob("*_gtFine_labelIds.png"))
    first = Image.open(files[0]).copy()
    for p in files[1:]:
        first.save(p)
    for p in swapped.rglob("*_gtFine_labelTrainIds.png"):
        p.unlink()
    prep.write_trainids(swapped, swapped, good)
    expect_stop(lambda: prep.polygon_crosscheck(swapped, swapped, 10, tmp, good), "files do not match")

    print("PREPARE_CITYSCAPES TEST OK (fake data: tests the check, not Cityscapes itself)")


if __name__ == "__main__":
    main()
