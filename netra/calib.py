"""Temperature scaling, the three auto-clear rules of PREREG_gate1.md, and metrics.

Everything here works on numpy arrays of logits (n, 5) and integer grades (n,).
Rules are fitted on the pooled source `cal` split only.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import beta
from sklearn.metrics import roc_auc_score

REFERABLE_FROM = 2


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single temperature minimising NLL on the calibration split."""
    def nll(log_t: float) -> float:
        p = softmax(logits / math.exp(log_t))
        return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()
    res = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(math.exp(res.x))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """ceil((n+1)(1-alpha))-th smallest score; +inf when the rank exceeds n."""
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    if n == 0 or rank > n:
        return float("inf")
    return float(np.sort(scores)[rank - 1])


# ---- V1: NetraSetu's shipped tiering (ordinal mode-interval score v3, stratified) ----
# Port of ml-pipeline/inference/branchAInfer.py assign_tier and calibration/conformalCalibrate.m.
STRATUM_OF = np.array([0, 0, 1, 1, 1])


def ordinal_scores(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return scores (n, 5) and mode (n,). Mode ties go to the higher grade."""
    n = len(p)
    mode = 4 - np.argmax(p[:, ::-1], axis=1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(p, axis=1)], axis=1)  # cs[:, j] = sum p[:, :j]
    s = np.zeros_like(p)
    for k in range(5):
        lo = np.minimum(mode, k)
        hi = np.maximum(mode, k)
        interval = cs[np.arange(n), hi + 1] - cs[np.arange(n), lo]
        s[:, k] = np.where(mode == k, 0.0, interval - p[:, k])
    return s, mode


def fit_v1(p: np.ndarray, y: np.ndarray, alpha_per_stratum=(0.30, 0.05), ref_target_miss=0.05) -> dict:
    s, _ = ordinal_scores(p)
    true_s = s[np.arange(len(y)), y]
    qhat = [conformal_quantile(true_s[STRATUM_OF[y] == k], alpha_per_stratum[k]) for k in (0, 1)]
    qhat = [min(q, 1.0) for q in qhat]  # saturation as in conformalCalibrate.m
    p_ref = p[:, REFERABLE_FROM:].sum(axis=1)[y >= REFERABLE_FROM]
    rank = math.ceil((len(p_ref) + 1) * ref_target_miss)
    thr = 0.0 if len(p_ref) == 0 or rank > len(p_ref) or rank < 1 else float(np.sort(p_ref)[rank - 1])
    return {"qhat": qhat, "referable_threshold": thr}


def apply_v1(p: np.ndarray, fit: dict) -> np.ndarray:
    """Boolean auto-clear (Tier A) per case."""
    eps = 1e-9
    s, mode = ordinal_scores(p)
    q = np.array(fit["qhat"])[STRATUM_OF][None, :]
    in_set = s <= q + eps
    in_set[np.arange(len(p)), mode] = True
    high = 4 - np.argmax(in_set[:, ::-1], axis=1)
    p_ref = p[:, REFERABLE_FROM:].sum(axis=1)
    return (high < REFERABLE_FROM) & (p_ref < fit["referable_threshold"] - eps)


# ---- V2: split conformal APS, alpha = 0.05 ----
# Randomised APS (Romano, Sesia & Candes 2020): score = mass of classes ranked above
# the label + U * p(label). The deterministic variant puts nearly every class in the set
# and auto-clears almost nothing. U is drawn from a fixed seed, so results reproduce.
# The top-1 class is always kept, so an empty set never auto-clears a case.
APS_SEED = 20261220


def _aps_parts(p: np.ndarray, seed: int):
    order = np.argsort(-p, axis=1, kind="stable")
    ps = np.take_along_axis(p, order, axis=1)
    before = np.cumsum(ps, axis=1) - ps
    u = np.random.default_rng(seed).random(len(p))
    return order, ps, before, u


def fit_v2(p: np.ndarray, y: np.ndarray, alpha: float = 0.05, seed: int = APS_SEED) -> dict:
    order, ps, before, u = _aps_parts(p, seed)
    pos = np.argmax(order == y[:, None], axis=1)
    r = np.arange(len(y))
    scores = before[r, pos] + u * ps[r, pos]
    return {"qhat": conformal_quantile(scores, alpha)}


def apply_v2(p: np.ndarray, fit: dict, seed: int = APS_SEED + 1) -> np.ndarray:
    order, ps, before, u = _aps_parts(p, seed)
    keep_sorted = before + u[:, None] * ps <= fit["qhat"] + 1e-12
    keep_sorted[:, 0] = True
    in_set = np.zeros_like(keep_sorted)
    np.put_along_axis(in_set, order, keep_sorted, axis=1)
    return ~in_set[:, REFERABLE_FROM:].any(axis=1)


# ---- V3: threshold on P(grade >= 2) for 95% referable sensitivity ----
def fit_v3(p: np.ndarray, y: np.ndarray, target_sens: float = 0.95) -> dict:
    p_ref = np.sort(p[:, REFERABLE_FROM:].sum(axis=1)[y >= REFERABLE_FROM])
    k = math.floor(len(p_ref) * (1 - target_sens))  # cases allowed below the threshold
    thr = float(p_ref[k]) if len(p_ref) else 0.0
    return {"threshold": thr}


def apply_v3(p: np.ndarray, fit: dict) -> np.ndarray:
    return p[:, REFERABLE_FROM:].sum(axis=1) < fit["threshold"]


RULES = {"V1": (fit_v1, apply_v1), "V2": (fit_v2, apply_v2), "V3": (fit_v3, apply_v3)}


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    a = (1 - conf) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(a, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a, k + 1, n - k))
    return lo, hi


def rule_metrics(p: np.ndarray, y: np.ndarray, clear: np.ndarray) -> dict:
    ref = y >= REFERABLE_FROM
    sev = y >= 3
    k, n = int((clear & ref).sum()), int(ref.sum())
    lo, hi = clopper_pearson(k, n)
    p_ref = p[:, REFERABLE_FROM:].sum(axis=1)
    auc = roc_auc_score(ref, p_ref) if 0 < ref.sum() < len(ref) else float("nan")
    flagged = ~clear
    return {
        "n": int(len(y)), "n_referable": n, "fac_k": k,
        "fac": k / n if n else float("nan"), "fac_lo": lo, "fac_hi": hi,
        "fac_grade3plus": float((clear & sev).sum() / sev.sum()) if sev.sum() else float("nan"),
        "auto_clear": float(clear.mean()),
        "auc": float(auc),
        "sens": float((flagged & ref).sum() / n) if n else float("nan"),
        "spec": float((clear & ~ref).sum() / (~ref).sum()) if (~ref).sum() else float("nan"),
    }


def decide(fac_table: dict[str, dict]) -> str:
    """fac_table: target -> {"fac": .., "fac_lo": ..} for one rule. Returns GO/WAIT/NO-GO."""
    over = [t for t, m in fac_table.items() if m["fac"] > 0.05]
    lo_over = [t for t, m in fac_table.items() if m["fac_lo"] > 0.05]
    if len(over) >= 2 or lo_over:
        return "GO"
    if len(over) == 1:
        return "WAIT"
    return "NO-GO"
