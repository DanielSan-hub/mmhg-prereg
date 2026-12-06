"""Budget accounting: wall time, peak GPU memory, number of forward passes."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager
from typing import Dict

import torch


class ForwardCounter:
    """Counts forward calls of a module (e.g. the CLIP visual tower)."""

    def __init__(self, module: torch.nn.Module):
        self.n = 0
        self._h = module.register_forward_pre_hook(lambda m, i: self._inc())

    def _inc(self):
        self.n += 1

    def close(self):
        self._h.remove()


class Budget:
    def __init__(self):
        self.records: Dict[str, Dict] = {}

    @contextmanager
    def track(self, name: str, **info):
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        yield
        if cuda:
            torch.cuda.synchronize()
        rec = self.records.setdefault(name, {"seconds": 0.0, "calls": 0, "peak_mem_mb": 0.0, **info})
        rec["seconds"] += time.perf_counter() - t0
        rec["calls"] += 1
        if cuda:
            rec["peak_mem_mb"] = max(rec["peak_mem_mb"], torch.cuda.max_memory_allocated() / 2 ** 20)
        rec["device"] = torch.cuda.get_device_name(0) if cuda else "cpu"

    def gpu_hours(self) -> float:
        return sum(r["seconds"] for r in self.records.values() if r.get("device", "cpu") != "cpu") / 3600

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"records": self.records, "gpu_hours_total": self.gpu_hours()}, f, indent=1)
