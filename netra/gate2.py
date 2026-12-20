"""Gate 2 (PREREG_gate2.md): recalibrating auto-clear at a new site from k labels.

Pure numpy, on cached logits. Methods:
  M0  Gate 1 V1, source-only (reference)
  M1  site class-conditional conformal on k patient-grouped site labels
  M2  weighted conformal (Tibshirani et al. 2019) with a source-vs-site domain classifier, no site labels
  M3  propensity-enriched labelling (Poisson, pi = 0.2 + 0.8 * P_max) + weighted class-conditional conformal
Auto-clear = P(grade >= 2) < thr. FAC = auto-cleared referable / referable, on site-eval.
"""
from __future__ import annotations

import math

import numpy as np

from netra import calib

REF = calib.REFERABLE_FROM
METHODS = ("M0", "M1", "M2", "M3")


def p_referable(p: np.ndarray) -> np.ndarray:
    return p[:, REF:].sum(axis=1)


# ---------------------------------------------------------------- thresholds
def weighted_cc_threshold(scores: np.ndarray, weights: np.ndarray, w_test: float, alpha: float) -> float:
    """Weighted lower conformal threshold on referable calibration scores.

    p_i = w_i / (sum w + w_test); thr = s_(r) for the largest r with p_(1) + ... + p_(r) <= alpha,
    0 if none. With equal weights and w_test equal to them this is the floor(alpha (n + 1))-th
    smallest score, i.e. M1.
    """
    scores = np.asarray(scores, float)
    weights = np.asarray(weights, float)
    if len(scores) == 0:
        return 0.0
    order = np.argsort(scores, kind="stable")
    s, w = scores[order], weights[order]
    cum = np.cumsum(w) / (w.sum() + w_test)
    ok = np.nonzero(cum <= alpha + 1e-12)[0]
    return float(s[ok[-1]]) if len(ok) else 0.0


def m1_threshold(ref_scores: np.ndarray, alpha: float) -> float:
    """floor(alpha (n_r + 1))-th smallest referable score; 0 if that rank is < 1."""
    n = len(ref_scores)
    r = math.floor(alpha * (n + 1))
    if r < 1:
        return 0.0
    return float(np.sort(ref_scores)[r - 1])


# ---------------------------------------------------------------- sampling
def patient_groups(patient_ids, image_ids) -> np.ndarray:
    """Integer group per image; an image without a patient id is its own patient."""
    keys = [f"p:{p}" if isinstance(p, str) and p.strip() else f"i:{i}" for p, i in zip(patient_ids, image_ids)]
    _, g = np.unique(np.array(keys), return_inverse=True)
    return g


def sample_by_patient(groups: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Patients in random order until at least k images are taken (last patient kept whole)."""
    uniq = np.unique(groups)
    sizes = np.bincount(groups, minlength=uniq.max() + 1)
    order = rng.permutation(uniq)
    n_needed = np.searchsorted(np.cumsum(sizes[order]), k) + 1
    chosen = order[:n_needed]
    return np.isin(groups, chosen)


def poisson_inclusion(pi: np.ndarray, sizes: np.ndarray, k: float) -> np.ndarray:
    """q = min(1, c * pi) per patient, c chosen so that sum(q * sizes) = k."""
    if k >= sizes.sum():
        return np.ones_like(pi)
    lo, hi = 0.0, 1.0 / pi.min()
    for _ in range(100):
        c = (lo + hi) / 2
        if (np.minimum(1.0, c * pi) * sizes).sum() < k:
            lo = c
        else:
            hi = c
    return np.minimum(1.0, hi * pi)


# ---------------------------------------------------------------- domain classifier (M2)
def fit_logreg(x: np.ndarray, y: np.ndarray, l2: float = 1e-3, iters: int = 50) -> np.ndarray:
    """L2 logistic regression by Newton steps. x already includes an intercept column."""
    w = np.zeros(x.shape[1])
    for _ in range(iters):
        z = np.clip(x @ w, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = x.T @ (p - y) + l2 * w
        h = (x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(len(w))
        step = np.linalg.solve(h, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def domain_weights(src_logp: np.ndarray, site_logp: np.ndarray):
    """Return w(x) = dP_site / dP_src from a source-vs-site classifier on log-softmax features."""
    feats = np.vstack([src_logp, site_logp])
    mu, sd = feats.mean(0), feats.std(0) + 1e-8

    def design(f):
        return np.hstack([np.ones((len(f), 1)), (f - mu) / sd])

    y = np.r_[np.zeros(len(src_logp)), np.ones(len(site_logp))]
    coef = fit_logreg(design(feats), y)
    prior = len(src_logp) / len(site_logp)

    def w(f):
        return np.exp(np.clip(design(f) @ coef, -30, 30)) * prior
    return w


# ---------------------------------------------------------------- metrics
def fac_and_clear(clear: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    ref = y >= REF
    n_ref = int(ref.sum())
    fac = float((clear & ref).sum() / n_ref) if n_ref else float("nan")
    return fac, float(clear.mean()) if len(clear) else float("nan"), n_ref


def run_target(src_logits, src_y, t, v1_fit, tgt_logits, tgt_y, groups, ks, draws, seed, alpha=0.05):
    """Per-draw rows for one target. All probabilities at the source temperature t."""
    src_p = calib.softmax(src_logits / t)
    tgt_p = calib.softmax(tgt_logits / t)
    P = p_referable(tgt_p)
    src_P = p_referable(src_p)

    # M0: Gate 1 V1, source-only
    clear_m0 = calib.apply_v1(tgt_p, v1_fit)
    # M2: weighted conformal, no site labels
    wfun = domain_weights(np.log(np.clip(src_p, 1e-12, None)), np.log(np.clip(tgt_p, 1e-12, None)))
    src_ref = src_y >= REF
    w_src = wfun(np.log(np.clip(src_p[src_ref], 1e-12, None)))
    w_site = wfun(np.log(np.clip(tgt_p, 1e-12, None)))
    thr_m2 = weighted_cc_threshold(src_P[src_ref], w_src, float(w_site.mean()), alpha)
    clear_m2 = P < thr_m2

    # M3 inclusion probabilities per patient
    n_groups = groups.max() + 1
    sizes = np.bincount(groups, minlength=n_groups)
    pmax = np.zeros(n_groups)
    np.maximum.at(pmax, groups, P)
    pi = 0.2 + 0.8 * pmax

    rows = []
    rng = np.random.default_rng(seed)
    for k in ks:
        q = poisson_inclusion(pi, sizes, k)
        for d in range(draws):
            # M1 (and the site-eval used for M0, M2)
            lab = sample_by_patient(groups, k, rng)
            ev = ~lab
            ref_lab = lab & (tgt_y >= REF)
            thr_m1 = m1_threshold(P[ref_lab], alpha)
            for name, clear, n_lab, n_ref_lab in (
                ("M0", clear_m0, 0, 0),
                ("M1", P < thr_m1, int(lab.sum()), int(ref_lab.sum())),
                ("M2", clear_m2, 0, 0),
            ):
                fac, ac, n_ref = fac_and_clear(clear[ev], tgt_y[ev])
                rows.append(dict(k=k, method=name, draw=d, fac=fac, auto_clear=ac, n_ref_eval=n_ref,
                                 n_labelled=n_lab, n_ref_labelled=n_ref_lab))
            # M3: its own Poisson sample
            take = rng.random(n_groups) < q
            lab3 = take[groups]
            ref3 = lab3 & (tgt_y >= REF)
            wts = 1.0 / q[groups[ref3]]
            thr_m3 = weighted_cc_threshold(P[ref3], wts, float(wts.mean()) if len(wts) else 1.0, alpha)
            ev3 = ~lab3
            fac, ac, n_ref = fac_and_clear((P < thr_m3)[ev3], tgt_y[ev3])
            rows.append(dict(k=k, method="M3", draw=d, fac=fac, auto_clear=ac, n_ref_eval=n_ref,
                             n_labelled=int(lab3.sum()), n_ref_labelled=int(ref3.sum())))
    return rows, {"thr_m2": thr_m2, "w_site_mean": float(w_site.mean())}


def summarize(df):
    """df: per-draw rows with target, k, method. Returns one row per (target, k, method)."""
    import pandas as pd

    def agg(g):
        f = g["fac"].dropna()
        m, sd = f.mean(), f.std(ddof=1) if len(f) > 1 else 0.0
        half = 1.96 * sd / math.sqrt(max(len(f), 1))
        return pd.Series(dict(mean_fac=m, fac_ci_lo=m - half, fac_ci_hi=m + half,
                              frac_fac_over_5=float((f > 0.05).mean()),
                              median_auto_clear=float(g["auto_clear"].median()),
                              mean_n_labelled=float(g["n_labelled"].mean()),
                              mean_n_ref_labelled=float(g["n_ref_labelled"].mean()),
                              draws=len(g)))
    return df.groupby(["target", "k", "method"]).apply(agg).reset_index()


def valid_useful(row, fac_limit=0.05, ci_limit=0.055, min_clear=0.20) -> bool:
    return bool(row.mean_fac <= fac_limit and row.fac_ci_hi <= ci_limit and row.median_auto_clear >= min_clear)


def smallest_k(summary, target, method):
    s = summary[(summary.target == target) & (summary.method == method)].sort_values("k")
    for r in s.itertuples():
        if valid_useful(r):
            return int(r.k)
    return math.inf


def decide(summary, primaries, max_k=300) -> tuple[str, dict]:
    ks = {t: {"k1": smallest_k(summary, t, "M1"), "k3": smallest_k(summary, t, "M3")} for t in primaries}

    def method_pass(v):
        if v["k3"] == math.inf:
            return False
        return v["k3"] <= (v["k1"] / 2 if v["k1"] != math.inf else max_k / 2)

    any_ok = {t: min(v["k1"], v["k3"]) <= max_k for t, v in ks.items()}
    if all(method_pass(v) for v in ks.values()):
        return "PASS-METHOD", ks
    if all(any_ok.values()):
        return "PASS-BUDGET", ks
    if not any(any_ok.values()):
        return "FAIL", ks
    return "MIXED", ks


def label_check(clear: np.ndarray, y: np.ndarray) -> dict:
    """FAC of a rule by true grade (2, 3, 4) and the grade-2 share of auto-cleared referable eyes."""
    out = {}
    for g in (2, 3, 4):
        m = y == g
        out[f"fac_grade{g}"] = float(clear[m].mean()) if m.any() else float("nan")
        out[f"n_grade{g}"] = int(m.sum())
    missed = clear & (y >= REF)
    out["n_missed"] = int(missed.sum())
    out["grade2_share_of_missed"] = float((y[missed] == 2).mean()) if missed.any() else float("nan")
    return out
