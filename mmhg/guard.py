"""Source-only guard: training/tuning code must not be able to open target files.

Use as a context manager around every training, signature, utility-collection
or tuning step:

    with SourceOnlyGuard(forbidden_roots=cfg["target_roots"]):
        train(...)

Any `open`, `PIL.Image.open`, `np.load` or `cv2.imread` of a path under a
forbidden root raises `TargetAccessError`. Only `evaluate` runs outside it.
"""
from __future__ import annotations

import builtins
import os
from contextlib import ContextDecorator
from typing import Iterable


class TargetAccessError(PermissionError):
    pass


class SourceOnlyGuard(ContextDecorator):
    def __init__(self, forbidden_roots: Iterable[str]):
        self.roots = [os.path.realpath(r) for r in forbidden_roots if r]
        self._saved = []

    def _check(self, path):
        try:
            p = os.path.realpath(os.fspath(path))
        except TypeError:
            return
        for r in self.roots:
            if p == r or p.startswith(r.rstrip(os.sep) + os.sep):
                raise TargetAccessError(f"source-only violation: attempted to read {p}")

    def _wrap(self, mod, attr):
        orig = getattr(mod, attr)
        guard = self

        def wrapped(path, *a, **k):
            guard._check(path)
            return orig(path, *a, **k)

        setattr(mod, attr, wrapped)
        self._saved.append((mod, attr, orig))

    def __enter__(self):
        self._wrap(builtins, "open")
        try:
            from PIL import Image
            self._wrap(Image, "open")
        except ImportError:
            pass
        try:
            import numpy as np
            self._wrap(np, "load")
        except ImportError:
            pass
        try:
            import cv2
            self._wrap(cv2, "imread")
        except ImportError:
            pass
        return self

    def __exit__(self, *exc):
        for mod, attr, orig in reversed(self._saved):
            setattr(mod, attr, orig)
        self._saved.clear()
        return False
