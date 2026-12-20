import math

import numpy as np
import pandas as pd

from netra import gate2


def test_m1_valid_on_exchangeable_data():
    rng = np.random.default_rng(0)
    facs = []
    for _ in range(2000):
        cal = rng.beta(5, 2, size=40)       # referable P(grade >= 2) scores at the site
        test = rng.beta(5, 2, size=400)
        thr = gate2.m1_threshold(cal, 0.05)
        facs.append((test < thr).mean())
    assert np.mean(facs) <= 0.055


def test_m1_rank_and_small_n():
    s = np.arange(1, 40, dtype=float)       # n = 39 -> floor(0.05 * 40) = 2nd smallest
    assert gate2.m1_threshold(s, 0.05) == 2.0
    assert gate2.m1_threshold(np.arange(10.0), 0.05) == 0.0  # rank < 1: nothing auto-cleared


def test_weighted_quantile_equal_weights_matches_m1():
    rng = np.random.default_rng(1)
    for n in (5, 19, 39, 100, 257):
        s = rng.random(n)
        w = np.full(n, 3.0)
        assert gate2.weighted_cc_threshold(s, w, 3.0, 0.05) == gate2.m1_threshold(s, 0.05)


def test_weighted_quantile_hand_example():
    s = np.array([0.4, 0.1, 0.3, 0.2])
    w = np.array([1.0, 1.0, 1.0, 1.0])
    # p = w / (4 + 16) = 0.05 each; cumulative over sorted [0.1, 0.2, ...] = 0.05, 0.10 -> r = 1
    assert gate2.weighted_cc_threshold(s, w, 16.0, 0.05) == 0.1
    # a heavy low score uses up the budget at once -> nothing auto-cleared
    w2 = np.array([1.0, 10.0, 1.0, 1.0])
    assert gate2.weighted_cc_threshold(s, w2, 1.0, 0.05) == 0.0
    assert gate2.weighted_cc_threshold(np.array([]), np.array([]), 1.0, 0.05) == 0.0


def test_patient_grouped_sampling():
    pids = ["a", "a", "b", "c", "c", "c", "", ""]
    iids = [f"i{j}" for j in range(8)]
    g = gate2.patient_groups(pids, iids)
    assert g[0] == g[1] and g[3] == g[4] == g[5] and g[6] != g[7]
    rng = np.random.default_rng(2)
    sizes = np.bincount(g)
    for k in (1, 3, 5, 8):
        for _ in range(50):
            m = gate2.sample_by_patient(g, k, rng)
            # whole patients only
            for grp in np.unique(g):
                assert m[g == grp].all() or not m[g == grp].any()
            assert m.sum() >= k
            # stops at the first patient that reaches k: overshoot is less than one patient's images
            assert m.sum() < k + sizes.max()


def test_poisson_inclusion_hits_expected_size():
    rng = np.random.default_rng(3)
    pi = 0.2 + 0.8 * rng.random(500)
    sizes = rng.integers(1, 3, size=500)
    q = gate2.poisson_inclusion(pi, sizes, 100)
    assert math.isclose((q * sizes).sum(), 100, rel_tol=1e-6)
    assert (q <= 1).all() and (q > 0).all()
    assert gate2.poisson_inclusion(pi, sizes, sizes.sum() + 5).min() == 1.0


def test_domain_weights_identical_distributions_are_flat():
    rng = np.random.default_rng(4)
    a = rng.normal(size=(2000, 5))
    b = rng.normal(size=(1000, 5))
    w = gate2.domain_weights(a, b)(a)
    assert abs(np.median(w) - 1.0) < 0.15    # density ratio is 1 when nothing shifted


def test_decide_rules():
    def rows(t, method, ok_from):
        return [dict(target=t, k=k, method=method, mean_fac=0.04 if k >= ok_from else 0.08,
                     fac_ci_hi=0.045 if k >= ok_from else 0.09, median_auto_clear=0.3) for k in (50, 100, 200, 300)]
    s = pd.DataFrame(rows("a", "M1", 200) + rows("a", "M3", 100) + rows("b", "M1", 200) + rows("b", "M3", 50))
    assert gate2.decide(s, ["a", "b"])[0] == "PASS-METHOD"
    s = pd.DataFrame(rows("a", "M1", 200) + rows("a", "M3", 200) + rows("b", "M1", 100) + rows("b", "M3", 100))
    assert gate2.decide(s, ["a", "b"])[0] == "PASS-BUDGET"
    s = pd.DataFrame(rows("a", "M1", 999) + rows("a", "M3", 999) + rows("b", "M1", 999) + rows("b", "M3", 999))
    assert gate2.decide(s, ["a", "b"])[0] == "FAIL"
    s = pd.DataFrame(rows("a", "M1", 100) + rows("a", "M3", 999) + rows("b", "M1", 999) + rows("b", "M3", 999))
    assert gate2.decide(s, ["a", "b"])[0] == "MIXED"


def test_run_target_end_to_end_synthetic():
    from netra import calib
    rng = np.random.default_rng(5)

    def make(n, shift):
        y = rng.integers(0, 5, size=n)
        z = rng.normal(size=(n, 5)) + 2.5 * np.eye(5)[y] + shift
        return z, y
    src_z, src_y = make(800, 0.0)
    tgt_z, tgt_y = make(600, np.array([0.8, 0.4, 0, 0, 0]))  # site leans towards low grades
    t = calib.fit_temperature(src_z, src_y)
    v1 = calib.fit_v1(calib.softmax(src_z / t), src_y, (0.30, 0.05), 0.05)
    groups = gate2.patient_groups([f"p{i // 2}" for i in range(600)], [f"i{i}" for i in range(600)])
    rows, extras = gate2.run_target(src_z, src_y, t, v1, tgt_z, tgt_y, groups, [50, 200], 20, 2026)
    df = pd.DataFrame(rows).assign(target="x")
    assert set(df.method) == set(gate2.METHODS) and len(df) == 2 * 20 * 4
    s = gate2.summarize(df)
    assert len(s) == 8 and s.mean_fac.between(0, 1).all()
    m1 = s[(s.method == "M1") & (s.k == 200)].iloc[0]
    assert m1.mean_fac <= 0.08
    assert gate2.decide(s, ["x"], 200)[0] in ("PASS-METHOD", "PASS-BUDGET", "FAIL", "MIXED")
