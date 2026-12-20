"""Checks of the Gate 1 rules: shipped-tiering port, coverage, and decision rule."""
import json
from pathlib import Path

import numpy as np
import pytest

from netra import calib

GOLDEN = Path(__file__).resolve().parent / "data" / "v1_golden.json"


def _toy(n=4000, seed=0, shift=0.0):
    rng = np.random.default_rng(seed)
    y = rng.choice(5, size=n, p=[0.5, 0.15, 0.2, 0.08, 0.07])
    logits = rng.normal(0, 1, (n, 5))
    logits[np.arange(n), y] += 4.0 - shift
    return logits, y


def test_ordinal_score_matches_reference_definition():
    p = np.array([[0.1, 0.5, 0.2, 0.15, 0.05], [0.2, 0.2, 0.1, 0.1, 0.4], [0.3, 0.3, 0.2, 0.1, 0.1]])
    s, mode = calib.ordinal_scores(p)
    assert list(mode) == [1, 4, 1]  # tie goes to the higher grade
    for i in range(len(p)):
        for k in range(5):
            lo, hi = sorted((mode[i], k))
            ref = 0.0 if k == mode[i] else p[i, lo:hi + 1].sum() - p[i, k]
            assert s[i, k] == pytest.approx(ref)


def test_v1_matches_netrasetu_golden_vectors():
    """Tier A here must equal Tier A from NetraSetu's MATLAB-generated golden vectors."""
    g = json.loads(GOLDEN.read_text())
    p = np.array([c["probs"] for c in g["cases"]], dtype=float)
    _, mode = calib.ordinal_scores(p)
    assert list(mode) == [c["mode"] for c in g["cases"]]
    clear = calib.apply_v1(p, {"qhat": g["qhat"], "referable_threshold": g["referable_threshold"]})
    assert list(clear) == [c["tier"] == "A" for c in g["cases"]]


@pytest.mark.parametrize("rule", ["V1", "V2", "V3"])
def test_rules_hold_fac_in_distribution(rule):
    zc, yc = _toy(seed=1)
    zt, yt = _toy(seed=2)
    t = calib.fit_temperature(zc, yc)
    fit, apply = calib.RULES[rule]
    f = fit(calib.softmax(zc / t), yc)
    m = calib.rule_metrics(calib.softmax(zt / t), yt, apply(calib.softmax(zt / t), f))
    assert m["fac"] <= 0.07
    assert m["auto_clear"] >= 0.20


def test_shift_raises_fac():
    zc, yc = _toy(seed=1)
    zt, yt = _toy(seed=3, shift=3.0)
    p = calib.softmax(zc)
    f = calib.fit_v3(p, yc)
    m = calib.rule_metrics(calib.softmax(zt), yt, calib.apply_v3(calib.softmax(zt), f))
    assert m["fac"] > 0.05


def test_clopper_pearson_known_values():
    lo, hi = calib.clopper_pearson(0, 60)
    assert lo == 0.0 and hi == pytest.approx(0.0596, abs=5e-4)  # rule of three ~ 3/60
    lo, hi = calib.clopper_pearson(10, 100)
    assert lo == pytest.approx(0.0490, abs=5e-4) and hi == pytest.approx(0.1762, abs=5e-4)


def test_decision_rule():
    ok = {"fac": 0.03, "fac_lo": 0.01}
    bad = {"fac": 0.09, "fac_lo": 0.03}
    sure = {"fac": 0.12, "fac_lo": 0.07}
    assert calib.decide({"a": ok, "b": ok}) == "NO-GO"
    assert calib.decide({"a": bad, "b": ok}) == "WAIT"
    assert calib.decide({"a": bad, "b": bad}) == "GO"
    assert calib.decide({"a": sure, "b": ok}) == "GO"
