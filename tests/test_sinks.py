#!/usr/bin/env python
"""Unit checks of mmhg/sinks.py (CPU, seconds): recorders, the correction hooks, the window geometry, the
statistics and the decision. python tests/test_sinks.py"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mmhg import sinks as S  # noqa: E402


class Blk(nn.Module):
    def __init__(self, d=6, h=8):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, d))

    def forward(self, x):
        return x + self.mlp(x)


def test_main_calls():
    a, b, c = torch.zeros(3, 10), torch.zeros(1, 5), torch.zeros(2, 10)
    got = S._main_calls([a, b, c])
    assert [t.shape for t in got] == [a.shape, c.shape]
    assert [t.shape for t in S._main_calls([b])] == [b.shape]


def test_recorder_extra_call():
    blk = Blk()
    rec = S.NormRecorder([blk])
    rec.active = True
    blk(torch.randn(3, 17, 6))          # 3 windows, cls + 16 tokens
    blk(torch.randn(1, 5, 6))           # another input size (e.g. a global view): left out
    v, shapes = rec.take()
    rec.remove()
    assert tuple(v[0].shape) == (3, 16) and shapes[0] == [[3, 16], [1, 4]], shapes


def test_fix_hooks():
    torch.manual_seed(0)
    blk = Blk()
    x = torch.randn(2, 5, 6)
    ref = blk(x)
    seen = {}
    fix = S.RegisterFix([blk], {0: [1, 3]}, "cls")          # pre-hooks run in order: the observer goes after
    h = blk.mlp[2].register_forward_pre_hook(lambda m, a: seen.__setitem__("in", a[0].clone()))
    blk(x)
    fix.remove()
    h.remove()
    hid = torch.relu(blk.mlp[0](x))
    after = seen["in"]
    assert torch.all(after[:, 1:, [1, 3]] == 0), "patch activations of the chosen neurons must be 0"
    peak = hid[:, 1:, [1, 3]].max(dim=1).values
    assert torch.allclose(after[:, 0, [1, 3]], torch.maximum(hid[:, 0, [1, 3]], peak))
    keep = [j for j in range(8) if j not in (1, 3)]
    assert torch.allclose(after[:, :, keep], hid[:, :, keep]), "other neurons untouched"
    assert fix.fired == {0: 1}
    fix = S.RegisterFix([blk], {0: [1, 3]}, "zero")
    seen.clear()
    h = blk.mlp[2].register_forward_pre_hook(lambda m, a: seen.__setitem__("in", a[0].clone()))
    blk(x)
    fix.remove()
    h.remove()
    assert torch.allclose(seen["in"][:, 0], hid[:, 0]) and torch.all(seen["in"][:, 1:, [1, 3]] == 0)
    assert torch.equal(blk(x), ref), "hooks removed: output back to the original"


def test_geometry():
    geom = {"H": 8, "W": 12, "K": 8, "coords": [(0, 0), (0, 4)]}
    sink = torch.zeros(2, 16, dtype=torch.bool)          # 4 x 4 tokens per window, 2 px each
    sink[1, 4 * 1 + 2] = True                             # window 2, token row 1, col 2
    mask = S.sink_pixel_mask(sink, geom)
    ys, xs = np.nonzero(mask)
    assert (ys.min(), ys.max(), xs.min(), xs.max()) == (2, 3, 8, 9), (ys, xs)
    assert S.sink_pixel_mask(torch.zeros(3, 16, dtype=torch.bool), geom) is None


def test_neurons_only_up_to_emergence():
    """Sinks are born in block 1 (planted neuron 0); a block-3 neuron reacts even more strongly to them, and another
    block-3 neuron makes a few more sinks, so block 3 has the most. Calibration must still pick neurons only in
    blocks <= the emergence block (1), the planted one among them (searching up to l* = 3 would not)."""
    from types import SimpleNamespace
    torch.manual_seed(0)
    d, h = 6, 8
    blocks = nn.ModuleList([Blk(d, h) for _ in range(4)])
    u = torch.zeros(d); u[0] = 1.0
    v = torch.zeros(d); v[1] = 1.0
    with torch.no_grad():
        for b in blocks:
            b.mlp[0].weight.mul_(0.1); b.mlp[2].weight.mul_(0.1)
        blocks[1].mlp[0].weight[0] = 4.0 * u; blocks[1].mlp[0].bias[0] = -4.0      # fires where x[0] > 1
        blocks[1].mlp[2].weight[:, 0] = 40.0 * v                                     # writes a large vector
        blocks[3].mlp[0].weight[0] = 5.0 * v; blocks[3].mlp[0].bias[0] = -20.0      # reacts to the sinks, strongly
        w = torch.zeros(d); w[2] = 1.0
        z = torch.zeros(d); z[3] = 1.0
        blocks[3].mlp[0].weight[1] = 4.0 * w; blocks[3].mlp[0].bias[1] = -4.0       # late sinks where x[2] > 1
        blocks[3].mlp[2].weight[:, 1] = 40.0 * z
    vis = SimpleNamespace(blocks=blocks)
    model = SimpleNamespace(sem_seg_head=SimpleNamespace(predictor=SimpleNamespace(clip_model=SimpleNamespace(visual=vis))))

    def predict_fn(m, img):
        x = torch.from_numpy(img)
        for b in blocks:
            x = b(x)

    rng = np.random.default_rng(0)
    imgs = []
    for _ in range(6):
        x = rng.normal(0, 0.6, (2, 17, d)).astype(np.float32)
        hot = rng.choice(16, 2, replace=False) + 1
        x[:, hot, 0] = 1.8                       # not high-norm yet; the planted neuron turns them into sinks in block 1
        late = [k for k in range(1, 17) if k not in set(hot.tolist())][:1]
        x[:, late, 2] = 1.8                      # one more per window, made a sink only in block 3
        imgs.append(x)
    cal = S.calibrate(predict_fn, model, imgs, tau_factor=3.0, k=4, seed=0)
    assert cal["lstar"] == 3 and cal["emerge"] == 1, (cal["lstar"], cal["emerge"], cal["sink_fraction"])
    assert set(cal["neurons"]) <= {0, 1} and 0 in cal["neurons"].get(1, []), cal["neurons"]
    assert set(cal["control"]) == set(cal["neurons"])


def _rows(gain_cls, sinks_up, n=30, C=4, seed=0):
    """Synthetic rows: base confusion with some errors; cls fixes `gain_cls` of the errors under the adverse versions."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for c in [S.ORIGINAL] + S.CONDITIONS:
            adverse = c != S.ORIGINAL
            cm = np.diag(rng.integers(80, 120, C)).astype(np.int64)
            err = int(rng.integers(20, 40)) * (2 if adverse else 1)
            cm[0, 1] += err
            fixed = cm.copy()
            if adverse and gain_cls:
                k = int(err * gain_cls)
                fixed[0, 1] -= k
                fixed[0, 0] += k
            sf = 0.02 * (1.5 if (adverse and sinks_up) else 1.0) + rng.normal(0, 0.002)
            base = {"cm": cm, "sink_frac": sf, "err_in": 30 if sinks_up else 10, "n_in": 100,
                    "err_out": 10, "n_out": 100}
            arms = {"base": base, "cls": {"cm": fixed, "sink_frac": sf * 0.1, "changed": 0.01},
                    "zero": {"cm": cm, "sink_frac": sf * 0.2, "changed": 0.01},
                    "rand": {"cm": cm, "sink_frac": sf, "changed": 0.001}}
            rows.append({"id": f"c/s_{i:06d}_000019", "seq": f"s_{i:06d}", "cond": c, "arms": arms})
    return rows


def test_decisions():
    rule = dict(S.RULE, n_boot=200)
    r = S.analyse(_rows(0.6, True), seen=[0, 1], n_classes=4, rule=rule, has_fix=True)
    assert r["decision"] == "VIVA", r["decision"]
    assert r["mechanism"] and r["G"]["value"] > 0.5 and abs(r["G0"]["value"]) < 1e-9
    assert abs(r["conditions"]["night"]["sink_ratio"] - 1.5) < 0.1
    r = S.analyse(_rows(0.0, True), seen=[0, 1], n_classes=4, rule=rule, has_fix=True)
    assert r["decision"] == "MECCANISMO SÌ, CORREZIONE NO", r["decision"]
    r = S.analyse(_rows(0.0, False), seen=[0, 1], n_classes=4, rule=rule, has_fix=True)
    assert r["decision"] == "MORTA", r["decision"]
    md = S.to_markdown(r, {"lstar": 3, "sink_fraction": {3: 0.02}, "neurons": {1: [2]}},
                       {"tau_factor": 3.0, "rule_text": "x"})
    assert "ESITO: MORTA" in md and "| night |" in md


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok {name}")
    print("TEST SINKS OK")
