"""Config files: YAML with ${VAR} expanded from the environment (MMHG_HOME comes from mmhg.env, written by setup.sh)."""
from __future__ import annotations

import os
import sys

import yaml


def expand_env(x):
    """${VAR} in every string; an unresolved variable stops the program with a hint."""
    if isinstance(x, dict):
        return {k: expand_env(v) for k, v in x.items()}
    if isinstance(x, list):
        return [expand_env(v) for v in x]
    if isinstance(x, str) and "$" in x:
        y = os.path.expandvars(x)
        if "${" in y or y.startswith("$"):
            sys.exit(f"config: variable not set in {x!r} (did you `source mmhg.env`?)")
        return y
    return x


def load_yaml(path):
    with open(path) as f:
        return expand_env(yaml.safe_load(f))
