"""Load config.yaml, overlaid by config.local.yaml when present."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path | None = None) -> dict:
    """Read the config. An explicit path wins; otherwise config.yaml + config.local.yaml."""
    if path is not None:
        with open(path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        base_dir = Path(path).resolve().parent
    else:
        with open(REPO_ROOT / "config.yaml", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        local = REPO_ROOT / "config.local.yaml"
        if local.is_file():
            with open(local, encoding="utf-8") as f:
                cfg = _merge(cfg, yaml.safe_load(f) or {})
        base_dir = REPO_ROOT
    work = Path(cfg["work_dir"])
    cfg["work_dir"] = str(work if work.is_absolute() else (base_dir / work))
    man = Path(cfg.get("manifest_dir", "data"))
    cfg["manifest_dir"] = str(man if man.is_absolute() else (base_dir / man))
    if "gate1" in cfg:
        runs = Path(cfg["gate1"].get("runs_dir", "runs/gate1"))
        cfg["gate1"]["runs_dir"] = str(runs if runs.is_absolute() else (base_dir / runs))
    return cfg


def work_path(cfg: dict, *parts: str) -> Path:
    p = Path(cfg["work_dir"]).joinpath(*parts)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
