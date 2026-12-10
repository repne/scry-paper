from __future__ import annotations

import math
import re
import string
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def normalize_qa_answer(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"^\s*(?:answer|final answer)\s*[:\-]\s*", "", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_em_and_f1(pred: str, golds: Sequence[str]) -> Tuple[int, float]:
    p_norm = normalize_qa_answer(pred)
    p_toks = p_norm.split()
    best_em = 0
    best_f1 = 0.0
    for g in golds:
        g_norm = normalize_qa_answer(g)
        if not g_norm:
            continue
        if p_norm == g_norm:
            return 1, 1.0
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            continue
        common = Counter(p_toks) & Counter(g_toks)
        n_same = sum(common.values())
        if n_same == 0:
            continue
        prec = n_same / len(p_toks)
        rec = n_same / len(g_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
    return best_em, round(float(best_f1), 6)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def tango_score_z(n: int, b10: int, b01: int, delta0: float) -> float:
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
    margin_pp: float = 0.0,
    strict_margin_pp: float = 2.0,
    seed: int = 42,
) -> Dict[str, Any]:
    rh = np.asarray(reference_hits, dtype=np.int64)
    ch = np.asarray(candidate_hits, dtype=np.int64)
    assert rh.shape == ch.shape and rh.ndim == 1
    n = int(rh.shape[0])
    if n == 0:
        return {
            "n": 0,
            "reference_acc_pct": 0.0,
            "candidate_acc_pct": 0.0,
            "diff_pp": 0.0,
            "tango_95_ci_pp": [0.0, 0.0],
            "superior_95": False,
        }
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
        "b11": b11,
        "b10_losses": b10,
        "b01_gains": b01,
        "b00": b00,
        "discordant_flip_rate_pct": round(flip_rate_pct, 3),
        "tango_1sided_95_lower_pp": round(100.0 * tango_lb_95_1s, 3),
        "tango_90_tost_ci_pp": [round(100.0 * tango_lb_95_1s, 3), round(100.0 * tango_ub_95_1s, 3)],
        "tango_95_ci_pp": [round(100.0 * tango_ci95_lo, 3), round(100.0 * tango_ci95_hi, 3)],
        "superior_95": bool(tango_ci95_lo > 0.0),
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


def compute_ece(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 15,
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return {"ece": 0.0, "brier": 0.0, "n": 0, "n_bins": n_bins, "bins": []}

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            bins_out.append({"bin": b, "lo": round(lo, 4), "hi": round(hi, 4), "count": 0, "acc": None, "conf": None})
            continue
        acc = float(y[mask].mean())
        conf = float(p[mask].mean())
        ece += (cnt / n) * abs(acc - conf)
        bins_out.append(
            {
                "bin": b,
                "lo": round(lo, 4),
                "hi": round(hi, 4),
                "count": cnt,
                "acc": round(acc, 4),
                "conf": round(conf, 4),
            }
        )
    brier = float(np.mean((p - y) ** 2))
    return {
        "ece": round(float(ece), 5),
        "brier": round(float(brier), 5),
        "n": n,
        "n_bins": n_bins,
        "bins": bins_out,
    }


def select_topk_indices(scores: Sequence[float], k: int) -> List[int]:
    n = len(scores)
    k_eff = max(0, min(int(k), n))
    order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    return order[:k_eff]


def select_dynamic_indices(
    scores: Sequence[float],
    probs: Optional[Sequence[float]] = None,
    tau_sel: float = 0.5,
    min_k: int = 2,
    max_k: int = 4,
) -> List[int]:
    n = len(scores)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    if probs is None or len(probs) != n:
        return order[: min(max_k, n)]
    above = [i for i in order if float(probs[i]) > float(tau_sel)]
    if len(above) < min_k:
        return order[: min(min_k, n)]
    if len(above) > max_k:
        return above[:max_k]
    return above


def compute_chain_recall(selected: Sequence[int], gold_indices: Sequence[int]) -> int:
    g = set(int(x) for x in gold_indices)
    if not g:
        return 0
    s = set(int(x) for x in selected)
    return int(g.issubset(s))


def compute_fractional_gold_recall(selected: Sequence[int], gold_indices: Sequence[int]) -> float:
    g = set(int(x) for x in gold_indices)
    if not g:
        return 0.0
    s = set(int(x) for x in selected)
    return float(len(g & s)) / float(len(g))


def compute_final_hop_hit(selected: Sequence[int], gold_hop_order: Sequence[int]) -> Optional[int]:
    if not gold_hop_order:
        return None
    final_idx = int(gold_hop_order[-1])
    return int(final_idx in {int(x) for x in selected})


def summarize_regime_a_records(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}

    def _agg(sub: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        m = len(sub)
        if m == 0:
            return {"n": 0}

        def _sel(r: Dict[str, Any], key: str) -> Sequence[int]:
            if key in r and r[key] is not None:
                return r[key]
            if "selected_indices" in r and r["selected_indices"] is not None:
                return r["selected_indices"]
            return r.get("selected_dynamic") or []

        frac_kg = [compute_fractional_gold_recall(_sel(r, "selected_k_gold"), r.get("gold_indices") or []) for r in sub]
        frac_k4 = [compute_fractional_gold_recall(_sel(r, "selected_k4"), r.get("gold_indices") or []) for r in sub]
        frac_dyn = [compute_fractional_gold_recall(_sel(r, "selected_dynamic"), r.get("gold_indices") or []) for r in sub]

        fh_kg = [
            h for h in (compute_final_hop_hit(_sel(r, "selected_k_gold"), r.get("gold_hop_order") or []) for r in sub)
            if h is not None
        ]
        fh_k4 = [
            h for h in (compute_final_hop_hit(_sel(r, "selected_k4"), r.get("gold_hop_order") or []) for r in sub)
            if h is not None
        ]
        fh_dyn = [
            h for h in (compute_final_hop_hit(_sel(r, "selected_dynamic"), r.get("gold_hop_order") or []) for r in sub)
            if h is not None
        ]

        out: Dict[str, Any] = {
            "n": m,
            "chain_recall_k_gold_pct": round(100.0 * float(np.mean([int(r["chain_hit_k_gold"]) for r in sub])), 3),
            "chain_recall_k4_pct": round(100.0 * float(np.mean([int(r["chain_hit_k4"]) for r in sub])), 3),
            "chain_recall_dynamic_pct": round(100.0 * float(np.mean([int(r["chain_hit_dynamic"]) for r in sub])), 3),
            "fractional_gold_recall_k_gold_pct": round(100.0 * float(np.mean(frac_kg)), 3),
            "fractional_gold_recall_k4_pct": round(100.0 * float(np.mean(frac_k4)), 3),
            "fractional_gold_recall_dynamic_pct": round(100.0 * float(np.mean(frac_dyn)), 3),
            "final_hop_recall_k_gold_pct": (round(100.0 * float(np.mean(fh_kg)), 3) if fh_kg else None),
            "final_hop_recall_k4_pct": (round(100.0 * float(np.mean(fh_k4)), 3) if fh_k4 else None),
            "final_hop_recall_dynamic_pct": (round(100.0 * float(np.mean(fh_dyn)), 3) if fh_dyn else None),
            "mean_dynamic_k": round(float(np.mean([len(r["selected_dynamic"]) for r in sub])), 3),
        }
        if "em_hit" in sub[0] and sub[0]["em_hit"] is not None:
            out["e2e_em_pct"] = round(100.0 * float(np.mean([int(r["em_hit"]) for r in sub])), 3)
            out["e2e_f1_pct"] = round(100.0 * float(np.mean([float(r.get("f1", 0.0)) for r in sub])), 3)
        if "prompt_toks" in sub[0] and sub[0]["prompt_toks"] is not None:
            out["mean_prompt_toks"] = round(float(np.mean([int(r["prompt_toks"]) for r in sub])), 1)
        if "latency_ms" in sub[0] and sub[0]["latency_ms"] is not None:
            lats = [float(r["latency_ms"]) for r in sub if r.get("latency_ms") is not None]
            if lats:
                out["latency_ms"] = summarize_latency_ms(lats)
        return out

    summary: Dict[str, Any] = _agg(records)

    by_hop: Dict[str, Any] = {}
    hops_present = sorted({int(r["n_hops"]) for r in records})
    for h in hops_present:
        sub_h = [r for r in records if int(r["n_hops"]) == h]
        by_hop[f"{h}_hop"] = _agg(sub_h)
    sub_34 = [r for r in records if int(r["n_hops"]) in (3, 4)]
    if sub_34:
        by_hop["3_4_hop"] = _agg(sub_34)
    summary["by_hop"] = by_hop

    if any("title_disjoint_hotpot" in r for r in records):
        sub_disj = [r for r in records if bool(r.get("title_disjoint_hotpot"))]
        sub_ovlp = [r for r in records if not bool(r.get("title_disjoint_hotpot"))]
        summary["title_disjoint_hotpot_subset"] = _agg(sub_disj)
        summary["title_overlap_hotpot_subset"] = _agg(sub_ovlp)

    if any(r.get("direction") in ("bridge_before_answer", "answer_before_bridge") for r in records):
        b_first = [r for r in records if r.get("direction") == "bridge_before_answer"]
        a_first = [r for r in records if r.get("direction") == "answer_before_bridge"]
        b_agg = _agg(b_first)
        a_agg = _agg(a_first)
        gap_kg = round(abs(b_agg.get("chain_recall_k_gold_pct", 0.0) - a_agg.get("chain_recall_k_gold_pct", 0.0)), 3)
        gap_k4 = round(abs(b_agg.get("chain_recall_k4_pct", 0.0) - a_agg.get("chain_recall_k4_pct", 0.0)), 3)
        summary["directional_split"] = {
            "bridge_before_answer": b_agg,
            "answer_before_bridge": a_agg,
            "abs_gap_k_gold_pp": gap_kg,
            "abs_gap_k4_pp": gap_k4,
        }

    return summary


def summarize_order_invariance(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0}

    set_flips_kg = []
    set_flips_k4 = []
    hit_flips_kg = []
    hit_flips_k4 = []
    b_hits_kg, a_hits_kg = [], []
    b_hits_k4, a_hits_k4 = [], []

    for r in records:
        shs = r["shuffles"]
        kg_sets = [frozenset(s["selected_k_gold_cids"]) for s in shs]
        k4_sets = [frozenset(s["selected_k4_cids"]) for s in shs]
        kg_hits = [int(s["chain_hit_k_gold"]) for s in shs]
        k4_hits = [int(s["chain_hit_k4"]) for s in shs]

        set_flips_kg.append(int(len(set(kg_sets)) > 1))
        set_flips_k4.append(int(len(set(k4_sets)) > 1))
        hit_flips_kg.append(int(len(set(kg_hits)) > 1))
        hit_flips_k4.append(int(len(set(k4_hits)) > 1))

        for s in shs:
            d = s.get("direction")
            if d == "bridge_before_answer":
                b_hits_kg.append(int(s["chain_hit_k_gold"]))
                b_hits_k4.append(int(s["chain_hit_k4"]))
            elif d == "answer_before_bridge":
                a_hits_kg.append(int(s["chain_hit_k_gold"]))
                a_hits_k4.append(int(s["chain_hit_k4"]))

    b_kg_pct = round(100.0 * float(np.mean(b_hits_kg)), 3) if b_hits_kg else 0.0
    a_kg_pct = round(100.0 * float(np.mean(a_hits_kg)), 3) if a_hits_kg else 0.0
    b_k4_pct = round(100.0 * float(np.mean(b_hits_k4)), 3) if b_hits_k4 else 0.0
    a_k4_pct = round(100.0 * float(np.mean(a_hits_k4)), 3) if a_hits_k4 else 0.0

    return {
        "n_items": n,
        "n_shuffles": len(records[0]["shuffles"]),
        "set_flip_rate_k_gold_pct": round(100.0 * float(np.mean(set_flips_kg)), 3),
        "set_flip_rate_k4_pct": round(100.0 * float(np.mean(set_flips_k4)), 3),
        "chain_hit_flip_rate_k_gold_pct": round(100.0 * float(np.mean(hit_flips_kg)), 3),
        "chain_hit_flip_rate_k4_pct": round(100.0 * float(np.mean(hit_flips_k4)), 3),
        "directional_split": {
            "n_bridge_before_answer": len(b_hits_kg),
            "n_answer_before_bridge": len(a_hits_kg),
            "bridge_before_answer_k_gold_pct": b_kg_pct,
            "answer_before_bridge_k_gold_pct": a_kg_pct,
            "abs_gap_k_gold_pp": round(abs(b_kg_pct - a_kg_pct), 3),
            "bridge_before_answer_k4_pct": b_k4_pct,
            "answer_before_bridge_k4_pct": a_k4_pct,
            "abs_gap_k4_pp": round(abs(b_k4_pct - a_k4_pct), 3),
        },
    }


def summarize_sufficiency_records(
    records: Sequence[Dict[str, Any]],
    n_bins: int = 15,
) -> Dict[str, Any]:
    valid = [r for r in records if r.get("p_sufficient") is not None]
    if not valid:
        return {"n": 0, "auroc": None, "ece": None}
    y_true = [int(r["sufficient"]) for r in valid]
    y_prob = [float(r["p_sufficient"]) for r in valid]
    auroc = compute_auroc(y_true, y_prob)
    ece_d = compute_ece(y_true, y_prob, n_bins=n_bins)
    acc_05 = round(100.0 * float(np.mean([int((p >= 0.5) == bool(y)) for y, p in zip(y_true, y_prob)])), 3)

    by_mode: Dict[str, Any] = {}
    for mode in sorted({str(r.get("dropout_mode", "unknown")) for r in valid}):
        sub = [r for r in valid if str(r.get("dropout_mode", "unknown")) == mode]
        by_mode[mode] = {
            "n": len(sub),
            "mean_p_sufficient": round(float(np.mean([float(r["p_sufficient"]) for r in sub])), 4),
            "frac_pred_sufficient_05": round(float(np.mean([int(float(r["p_sufficient"]) >= 0.5) for r in sub])), 4),
        }

    return {
        "n": len(valid),
        "auroc": auroc,
        "ece": ece_d["ece"],
        "brier": ece_d["brier"],
        "acc_at_05_pct": acc_05,
        "ece_bins": ece_d["bins"],
        "by_dropout_mode": by_mode,
    }


def summarize_regime_b_routing_curve(
    records: Sequence[Dict[str, Any]],
    budgets: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
    seed: int = 42,
) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0, "curve": []}

    t1_ch = np.asarray([int(r["turn1_chain_hit"]) for r in records], dtype=np.int64)
    t2_ch = np.asarray([int(r["turn2_chain_hit"]) for r in records], dtype=np.int64)
    has_em = all(r.get("turn1_em_hit") is not None and r.get("turn2_em_hit") is not None for r in records)
    t1_em = np.asarray([int(r["turn1_em_hit"]) for r in records], dtype=np.int64) if has_em else None
    t2_em = np.asarray([int(r["turn2_em_hit"]) for r in records], dtype=np.int64) if has_em else None

    p_suff = np.asarray(
        [float(r["p_sufficient"]) if r.get("p_sufficient") is not None else 0.5 for r in records],
        dtype=np.float64,
    )
    asc_order = sorted(range(n), key=lambda i: (float(p_suff[i]), i))

    curve: List[Dict[str, Any]] = []
    matched_50: Dict[str, Any] = {}
    for b in budgets:
        k_esc = int(round(float(b) * n))
        esc_mask = np.zeros(n, dtype=bool)
        if k_esc > 0:
            esc_mask[asc_order[:k_esc]] = True

        routed_ch = np.where(esc_mask, t2_ch, t1_ch)
        rand_expected_ch = (1.0 - (k_esc / n)) * float(t1_ch.mean()) + (k_esc / n) * float(t2_ch.mean())

        rng = np.random.default_rng(seed + int(round(b * 1000)))
        rand_idx = rng.permutation(n)[:k_esc]
        rand_mask = np.zeros(n, dtype=bool)
        rand_mask[rand_idx] = True
        rand_ch = np.where(rand_mask, t2_ch, t1_ch)

        entry: Dict[str, Any] = {
            "budget": round(float(b), 3),
            "n_escalated": k_esc,
            "routed_chain_pct": round(100.0 * float(routed_ch.mean()), 3),
            "random_expected_chain_pct": round(100.0 * rand_expected_ch, 3),
            "gain_vs_random_chain_pp": round(100.0 * (float(routed_ch.mean()) - rand_expected_ch), 3),
            "tango_vs_random_chain": paired_binary_noninferiority(rand_ch.tolist(), routed_ch.tolist(), margin_pp=0.0),
        }
        if has_em and t1_em is not None and t2_em is not None:
            routed_em = np.where(esc_mask, t2_em, t1_em)
            rand_expected_em = (1.0 - (k_esc / n)) * float(t1_em.mean()) + (k_esc / n) * float(t2_em.mean())
            rand_em = np.where(rand_mask, t2_em, t1_em)
            entry["routed_em_pct"] = round(100.0 * float(routed_em.mean()), 3)
            entry["random_expected_em_pct"] = round(100.0 * rand_expected_em, 3)
            entry["gain_vs_random_em_pp"] = round(100.0 * (float(routed_em.mean()) - rand_expected_em), 3)
            entry["tango_vs_random_em"] = paired_binary_noninferiority(rand_em.tolist(), routed_em.tolist(), margin_pp=0.0)
        curve.append(entry)
        if abs(float(b) - 0.5) < 1e-6:
            matched_50 = entry

    return {
        "n": n,
        "turn1_chain_pct": round(100.0 * float(t1_ch.mean()), 3),
        "turn2_all_chain_pct": round(100.0 * float(t2_ch.mean()), 3),
        "turn1_em_pct": round(100.0 * float(t1_em.mean()), 3) if (has_em and t1_em is not None) else None,
        "turn2_all_em_pct": round(100.0 * float(t2_em.mean()), 3) if (has_em and t2_em is not None) else None,
        "matched_50pct_budget": matched_50,
        "curve": curve,
    }


def summarize_latency_ms(latencies_ms: Sequence[float]) -> Dict[str, Any]:
    arr = np.asarray(latencies_ms, dtype=np.float64)
    if arr.size == 0:
        return {"n": 0, "med_ms": 0.0, "mean_ms": 0.0, "p90_ms": 0.0, "p95_ms": 0.0}
    return {
        "n": int(arr.size),
        "med_ms": round(float(np.median(arr)), 3),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p90_ms": round(float(np.percentile(arr, 90.0)), 3),
        "p95_ms": round(float(np.percentile(arr, 95.0)), 3),
    }
