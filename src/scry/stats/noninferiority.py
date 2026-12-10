from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def tango_score_z(n: int, b10: int, b01: int, delta0: float) -> float:
    """Tango (1998) paired-proportion score Z-statistic for H0: p_cand - p_ref = delta0."""
    assert n > 0 and -1.0 < delta0 < 1.0
    a = 2.0 * n
    b = -((b01 + b10) + delta0 * (b01 - b10 - 2.0 * n))
    c = -b10 * delta0 * (1.0 - delta0)
    disc = max(0.0, b * b - 4.0 * a * c)
    p10_hat = (-b + math.sqrt(disc)) / (2.0 * a)
    p10_lo = max(0.0, -delta0)
    p10_hi = (1.0 - delta0) * 0.5
    p10_hat = min(max(p10_hat, p10_lo), p10_hi)
    var_term = max(1e-15, n * (2.0 * p10_hat + delta0 - delta0 * delta0))
    return ((b01 - b10) - n * delta0) / math.sqrt(var_term)


def invert_tango_bound(n: int, b10: int, b01: int, target_z: float) -> float:
    # tango_score_z is monotone decreasing in delta0 on (-1, 1); bisect to ~1e-24 precision.
    lo, hi = -0.999999, 0.999999
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if tango_score_z(n, b10, b01, mid) > target_z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def paired_binary_noninferiority(
    reference_hits: Sequence[int],
    candidate_hits: Sequence[int],
    margin_pp: float = 3.0,
    strict_margin_pp: float = 2.0,
    seed: int = 42,
) -> Dict:
    rh = np.asarray(reference_hits, dtype=np.int64)
    ch = np.asarray(candidate_hits, dtype=np.int64)
    assert rh.shape == ch.shape and rh.ndim == 1
    n = int(rh.shape[0])
    b11 = int(np.sum((rh == 1) & (ch == 1)))
    b10 = int(np.sum((rh == 1) & (ch == 0)))
    b01 = int(np.sum((rh == 0) & (ch == 1)))
    b00 = int(np.sum((rh == 0) & (ch == 0)))

    p_ref = float(rh.mean())
    p_cand = float(ch.mean())
    diff = p_cand - p_ref

    z95_1s = 1.6448536269514722
    z975 = 1.959963984540054
    tango_lb_95_1s = invert_tango_bound(n, b10, b01, +z95_1s)
    tango_ub_95_1s = invert_tango_bound(n, b10, b01, -z95_1s)
    tango_ci95_lo = invert_tango_bound(n, b10, b01, +z975)
    tango_ci95_hi = invert_tango_bound(n, b10, b01, -z975)

    delta_ni = -abs(margin_pp) / 100.0
    z_ni = tango_score_z(n, b10, b01, delta_ni)
    p_ni = 1.0 - _norm_cdf(z_ni)

    delta_strict = -abs(strict_margin_pp) / 100.0
    z_strict = tango_score_z(n, b10, b01, delta_strict)
    p_ni_strict = 1.0 - _norm_cdf(z_strict)

    rng = np.random.default_rng(seed)
    diffs = ch.astype(np.float64) - rh.astype(np.float64)
    idx = rng.integers(0, n, size=(10000, n))
    boot = diffs[idx].mean(axis=1)

    flip_rate_pct = 100.0 * (b10 + b01) / max(1, n)

    return {
        "n": n,
        "reference_acc_pct": round(100.0 * p_ref, 3),
        "candidate_acc_pct": round(100.0 * p_cand, 3),
        "diff_pp": round(100.0 * diff, 3),
        "gap_point_pp": round(-100.0 * diff, 3),
        "b11": b11,
        "b10_losses": b10,
        "b01_gains": b01,
        "b00": b00,
        "discordant_flip_rate_pct": round(flip_rate_pct, 3),
        "tango_1sided_95_lower_pp": round(100.0 * tango_lb_95_1s, 3),
        "tango_1sided_95_gap_ucb_pp": round(-100.0 * tango_lb_95_1s, 3),
        "tango_90_tost_ci_pp": [round(100.0 * tango_lb_95_1s, 3), round(100.0 * tango_ub_95_1s, 3)],
        "tango_95_ci_pp": [round(100.0 * tango_ci95_lo, 3), round(100.0 * tango_ci95_hi, 3)],
        "boot_1sided_95_lower_pp": round(float(100.0 * np.percentile(boot, 5.0)), 3),
        "boot_95_ci_pp": [
            round(float(100.0 * np.percentile(boot, 2.5)), 3),
            round(float(100.0 * np.percentile(boot, 97.5)), 3),
        ],
        "margin_pp": margin_pp,
        "z_ni": round(z_ni, 4),
        "p_noninferiority": round(p_ni, 6),
        "noninferior_at_margin": bool(tango_lb_95_1s > delta_ni),
        "strict_margin_pp": strict_margin_pp,
        "p_noninferiority_strict": round(p_ni_strict, 6),
        "noninferior_at_strict_margin": bool(tango_lb_95_1s > delta_strict),
    }


def paired_nll_noninferiority(
    reference_doc_nlls: Sequence[float],
    candidate_doc_nlls: Sequence[float],
    doc_tok_weights: Sequence[int],
    margin_nats: float = 0.010,
    seed: int = 42,
) -> Dict:
    b = np.asarray(reference_doc_nlls, dtype=np.float64)
    g = np.asarray(candidate_doc_nlls, dtype=np.float64)
    w = np.asarray(doc_tok_weights, dtype=np.float64)
    n = int(b.shape[0])
    d = g - b
    w_norm = w / w.sum()
    mean_dnll = float(np.sum(w_norm * d))
    se = float(math.sqrt(np.sum((w_norm ** 2) * ((d - mean_dnll) ** 2)) * (n / max(1, n - 1))))
    z95_1s = 1.6448536269514722
    ub_95_1s = mean_dnll + z95_1s * se
    z_ni = (mean_dnll - margin_nats) / max(se, 1e-15)
    p_ni = _norm_cdf(z_ni)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(10000, n))
    bw = w[idx]
    bd = d[idx]
    boot = (bw * bd).sum(axis=1) / bw.sum(axis=1)

    return {
        "n_docs": n,
        "total_tokens": int(w.sum()),
        "reference_ppl": round(math.exp(float(np.sum(w_norm * b))), 5),
        "candidate_ppl": round(math.exp(float(np.sum(w_norm * g))), 5),
        "delta_nll_nats": round(mean_dnll, 6),
        "se_nats": round(se, 6),
        "upper_95_1sided_nats": round(ub_95_1s, 6),
        "boot_upper_95_1sided_nats": round(float(np.percentile(boot, 95.0)), 6),
        "boot_95_ci_nats": [
            round(float(np.percentile(boot, 2.5)), 6),
            round(float(np.percentile(boot, 97.5)), 6),
        ],
        "margin_nats": margin_nats,
        "p_noninferiority": round(p_ni, 8),
        "noninferior_at_margin": bool(ub_95_1s < margin_nats),
    }


def compute_auroc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    n_pos = int(pos.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    u = float(ranks[pos].sum()) - n_pos * (n_pos + 1) / 2.0
    return round(u / (n_pos * n_neg), 4)
