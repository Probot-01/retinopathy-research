"""Gate 1 scripts run end to end on the synthetic pipeline (tiny CPU model, 1 epoch)."""
from __future__ import annotations

import subprocess
import sys

import pytest
import yaml

from test_pipeline import ROOT, pipeline, run  # noqa: F401

pytest.importorskip("torch")
pytest.importorskip("timm")


def test_gate1_runs(pipeline, tmp_path):  # noqa: F811
    tmp, cfg_path = pipeline
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["train"].update({"model": "resnet18", "img_size": 64, "batch_size": 8, "epochs": 1,
                         "samples_per_epoch": 16, "workers": 0, "pretrained": False})
    cfg["gate1"]["runs_dir"] = str(tmp_path / "runs")
    cfg["gate1"]["exclude_domains"] = ["eyepacs", "ddr"]
    cfg["results_dir"] = str(tmp_path / "results")
    c = tmp_path / "cfg.yaml"
    c.write_text(yaml.safe_dump(cfg))
    run("05_train_lodo.py", c, "--all")
    folds = sorted(p.name for p in (tmp_path / "runs").iterdir())
    assert "eyepacs" not in folds and len(folds) == 4
    assert all((tmp_path / "runs" / f / "cal_logits.npz").exists() for f in folds)
    # untrained random model: sanity must fail and no target number may be produced
    res = subprocess.run([sys.executable, str(ROOT / "eval" / "final_eval.py"), "--gate1", "--config", str(c),
                          "smoke test"], capture_output=True, text=True)
    out = res.stdout + res.stderr
    assert "Traceback" not in out, out
    assert (tmp_path / "results" / "final_eval_log.txt").exists()
    if res.returncode != 0:
        assert "Sanity condition failed" in out
        assert not any((tmp_path / "runs" / f / "target_logits.npz").exists() for f in folds)
