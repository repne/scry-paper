#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from scry.data.code_locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    assert_stage2_locks,
)
from scry.eval.metrics import select_dynamic_indices
from scry.eval.stage2_eval import _write_json

TAU_F1_GRID: np.ndarray = np.unique(
    np.round(
        np.concatenate([np.geomspace(1e-4, 0.1, 80), np.linspace(0.05, 0.99, 95)]),
        6,
    )
)


def _passage_f1(sel: Sequence[int], gold: Sequence[int]) -> float:
    s = set(int(x) for x in sel)
    g = set(int(x) for x in gold)
    if not s and not g:
        return 1.0
    if not s or not g:
        return 0.0
    tp = len(s & g)
    if tp == 0:
        return 0.0
    prec = tp / len(s)
    rec = tp / len(g)
    return 2.0 * prec * rec / (prec + rec)


def _select_unclamped(probs: Sequence[float], scores: Sequence[float], tau: float) -> List[int]:
    order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))
    sel = [i for i in order if float(probs[i]) >= tau]
    if not sel and order:
        sel = [order[0]]
    return sel


def _score_selections(
    items: Sequence[Dict[str, Any]],
    selections: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    rows: List[Tuple[int, float, int, int, int]] = []
    for it, sel in zip(items, selections):
        gold = [int(x) for x in it.get("gold_indices") or []]
        s_set = set(int(x) for x in sel)
        g_set = set(gold)
        f1 = _passage_f1(sel, gold)
        exact = int(s_set == g_set)
        chain = int(bool(g_set) and g_set.issubset(s_set))
        rows.append((int(it.get("n_hops", len(g_set) or 2)), f1, exact, chain, len(s_set)))

    def _agg(sub: Sequence[Tuple[int, float, int, int, int]]) -> Dict[str, Any]:
        if not sub:
            return {"n": 0}
        return {
            "n": len(sub),
            "passage_f1_pct": round(100.0 * float(np.mean([r[1] for r in sub])), 3),
            "exact_set_em_pct": round(100.0 * float(np.mean([r[2] for r in sub])), 3),
            "chain_recall_pct": round(100.0 * float(np.mean([r[3] for r in sub])), 3),
            "mean_k": round(float(np.mean([r[4] for r in sub])), 3),
        }

    out = _agg(rows)
    by_hop: Dict[str, Any] = {}
    for h in (2, 3, 4):
        sub = [r for r in rows if r[0] == h]
        if sub:
            by_hop[f"{h}_hop"] = _agg(sub)
    sub_34 = [r for r in rows if r[0] >= 3]
    if sub_34:
        by_hop["3_4_hop"] = _agg(sub_34)
    if by_hop:
        out["by_hop"] = by_hop
    return out


def _precompute_f1_matrix(
    items: Sequence[Dict[str, Any]],
    clamped_2_4: bool,
) -> Tuple[np.ndarray, List[List[int]]]:
    n = len(items)
    g_len = len(TAU_F1_GRID)
    f1_mat = np.zeros((n, g_len), dtype=np.float64)
    orders: List[List[int]] = []
    for i, it in enumerate(items):
        scores = [float(x) for x in it["scores"]]
        probs = [float(x) for x in it["probs"]]
        gold = set(int(x) for x in it["gold_indices"])
        order = sorted(range(len(scores)), key=lambda j: (-scores[j], j))
        orders.append(order)
        p_ord = [probs[j] for j in order]
        is_mono = all(p_ord[m] >= p_ord[m + 1] - 1e-12 for m in range(len(p_ord) - 1))
        if is_mono:
            k_f1 = [0.0] * (len(order) + 1)
            tp = 0
            for k in range(1, len(order) + 1):
                if order[k - 1] in gold:
                    tp += 1
                k_f1[k] = (2.0 * tp / (k + len(gold))) if tp > 0 else 0.0
            p_arr = np.asarray(p_ord, dtype=np.float64)
            counts = (p_arr[:, None] >= TAU_F1_GRID[None, :]).sum(axis=0)
            if clamped_2_4:
                ks = np.clip(counts, 2, min(4, len(order)))
            else:
                ks = np.clip(counts, 1, len(order))
            for gi in range(g_len):
                f1_mat[i, gi] = k_f1[int(ks[gi])]
        else:
            for gi, tau in enumerate(TAU_F1_GRID):
                if clamped_2_4:
                    sel = select_dynamic_indices(scores, probs=probs, tau_sel=float(tau), min_k=2, max_k=4)
                else:
                    sel = _select_unclamped(probs, scores, float(tau))
                f1_mat[i, gi] = _passage_f1(sel, gold)
    return f1_mat, orders


def _fit_oof_tau_f1(
    msq_items: Sequence[Dict[str, Any]],
    clamped_2_4: bool,
    n_folds: int = 5,
) -> Tuple[Dict[str, Any], float, List[float]]:
    n = len(msq_items)
    f1_mat, _ = _precompute_f1_matrix(msq_items, clamped_2_4=clamped_2_4)

    oof_sels: List[List[int]] = [[] for _ in range(n)]
    fold_taus: List[float] = []
    for f in range(n_folds):
        tr_mask = np.array([(i % n_folds) != f for i in range(n)], dtype=bool)
        va_idx = [i for i in range(n) if (i % n_folds) == f]
        best_g = int(np.argmax(f1_mat[tr_mask].mean(axis=0)))
        tau_f = float(TAU_F1_GRID[best_g])
        fold_taus.append(tau_f)
        for i in va_idx:
            it = msq_items[i]
            if clamped_2_4:
                oof_sels[i] = select_dynamic_indices(it["scores"], probs=it["probs"], tau_sel=tau_f, min_k=2, max_k=4)
            else:
                oof_sels[i] = _select_unclamped(it["probs"], it["scores"], tau_f)

    best_full_g = int(np.argmax(f1_mat.mean(axis=0)))
    tau_full = float(TAU_F1_GRID[best_full_g])
    oof_metrics = _score_selections(msq_items, oof_sels)
    oof_metrics["tau_f1_full_id"] = round(tau_full, 6)
    oof_metrics["tau_f1_oof_folds"] = [round(t, 6) for t in fold_taus]
    return oof_metrics, tau_full, fold_taus


def _apply_frozen_tau_f1(
    items: Sequence[Dict[str, Any]],
    tau_f1: float,
    clamped_2_4: bool,
) -> Dict[str, Any]:
    sels = [
        (
            select_dynamic_indices(it["scores"], probs=it["probs"], tau_sel=tau_f1, min_k=2, max_k=4)
            if clamped_2_4
            else _select_unclamped(it["probs"], it["scores"], tau_f1)
        )
        for it in items
    ]
    res = _score_selections(items, sels)
    res["tau_f1_applied_zero_shot"] = round(float(tau_f1), 6)
    return res


def _find_regime_a_json(base_dir: Path, ds: str, subdir: str = "eval") -> Optional[Path]:
    for d in (base_dir / subdir, base_dir):
        if not d.is_dir():
            continue
        for p in sorted(d.glob(f"{ds}_*.json")):
            if "_ans_" in p.name or p.name.startswith("order_invariance_") or p.name.startswith("sufficiency_"):
                continue
            return p
    return None


def _load_dev_items(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    rec = json.loads(path.read_text(encoding="utf-8"))
    items = rec.get("items") or []
    assert_stage2_locks([str(it["item_id"]) for it in items], context=str(path))
    return items, rec


def _aggregate_3seed(seed_entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not seed_entries:
        return {}
    out: Dict[str, Any] = {"n_seeds": len(seed_entries)}
    for ds in ("musique_dev", "2wiki_dev", "hotpotqa_val"):
        if not all(ds in se for se in seed_entries):
            continue
        out[ds] = {}
        for mode_k in seed_entries[0][ds].keys():
            if not all(mode_k in se[ds] and isinstance(se[ds][mode_k], dict) for se in seed_entries):
                continue
            m_out: Dict[str, Any] = {}
            for scalar_k in ("passage_f1_pct", "exact_set_em_pct", "chain_recall_pct", "mean_k", "tau_f1_full_id"):
                vals = [se[ds][mode_k].get(scalar_k) for se in seed_entries]
                if all(isinstance(v, (int, float)) for v in vals):
                    arr = np.asarray(vals, dtype=np.float64)
                    m_out[f"{scalar_k}_mean"] = round(float(arr.mean()), 3)
                    m_out[f"{scalar_k}_sd"] = round(float(arr.std(ddof=1)), 3) if len(arr) > 1 else 0.0
            if all("by_hop" in se[ds][mode_k] for se in seed_entries):
                m_out["by_hop"] = {}
                for hk in ("2_hop", "3_hop", "4_hop", "3_4_hop"):
                    if not all(hk in se[ds][mode_k]["by_hop"] for se in seed_entries):
                        continue
                    h_out: Dict[str, Any] = {}
                    for scalar_k in ("passage_f1_pct", "exact_set_em_pct", "chain_recall_pct", "mean_k"):
                        vals = [se[ds][mode_k]["by_hop"][hk].get(scalar_k) for se in seed_entries]
                        if all(isinstance(v, (int, float)) for v in vals):
                            arr = np.asarray(vals, dtype=np.float64)
                            h_out[f"{scalar_k}_mean"] = round(float(arr.mean()), 3)
                            h_out[f"{scalar_k}_sd"] = round(float(arr.std(ddof=1)), 3) if len(arr) > 1 else 0.0
                    m_out["by_hop"][hk] = h_out
            out[ds][mode_k] = m_out
    return out


def _evaluate_prob_model_dir(base_dir: Path, subdir: str = "eval") -> Optional[Dict[str, Any]]:
    msq_p = _find_regime_a_json(base_dir, "musique_dev", subdir=subdir)
    if msq_p is None:
        return None
    msq_items, msq_rec = _load_dev_items(msq_p)
    has_probs = bool(msq_items and msq_items[0].get("probs") is not None)

    res: Dict[str, Any] = {"source_dir": str(base_dir / subdir), "tau_sel_locked": msq_rec.get("tau_sel")}

    msq_out: Dict[str, Any] = {
        "locked_tau_sel_clamped_2_4": _score_selections(msq_items, [it["selected_dynamic"] for it in msq_items])
    }
    tau_unclamped: Optional[float] = None
    tau_clamped: Optional[float] = None
    if has_probs:
        msq_out["oof_tau_f1_unclamped_1_K"], tau_unclamped, _ = _fit_oof_tau_f1(msq_items, clamped_2_4=False)
        msq_out["oof_tau_f1_clamped_2_4"], tau_clamped, _ = _fit_oof_tau_f1(msq_items, clamped_2_4=True)
    res["musique_dev"] = msq_out

    for ds in ("2wiki_dev", "hotpotqa_val"):
        dp = _find_regime_a_json(base_dir, ds, subdir=subdir)
        if dp is None:
            continue
        d_items, _ = _load_dev_items(dp)
        d_out: Dict[str, Any] = {
            "locked_tau_sel_clamped_2_4": _score_selections(d_items, [it["selected_dynamic"] for it in d_items])
        }
        if has_probs and tau_unclamped is not None and tau_clamped is not None:
            d_out["id_tau_f1_unclamped_1_K"] = _apply_frozen_tau_f1(d_items, tau_unclamped, clamped_2_4=False)
            d_out["id_tau_f1_clamped_2_4"] = _apply_frozen_tau_f1(d_items, tau_clamped, clamped_2_4=True)
        res[ds] = d_out
    return res


def _evaluate_decoded_sft_dir(base_dir: Path) -> Optional[Dict[str, Any]]:
    msq_p = _find_regime_a_json(base_dir, "musique_dev", subdir="eval")
    if msq_p is None:
        return None
    res: Dict[str, Any] = {"source_dir": str(base_dir)}
    for ds in ("musique_dev", "2wiki_dev", "hotpotqa_val"):
        dp = _find_regime_a_json(base_dir, ds, subdir="eval")
        if dp is None:
            continue
        items, _ = _load_dev_items(dp)
        raw_sels = [list(it.get("decoded_selected") if it.get("decoded_selected") is not None else it.get("selected_dynamic") or []) for it in items]
        clamp_sels = [list(it.get("selected_dynamic") or []) for it in items]
        pv = [int(bool(it.get("parse_valid", True))) for it in items if "parse_valid" in it]
        gt = [int(it["gen_tokens"]) for it in items if "gen_tokens" in it]
        ds_out: Dict[str, Any] = {
            "raw_unclamped": _score_selections(items, raw_sels),
            "clamped_2_4": _score_selections(items, clamp_sels),
        }
        if pv:
            ds_out["parse_valid_pct"] = round(100.0 * float(np.mean(pv)), 3)
        if gt:
            ds_out["mean_gen_tokens"] = round(float(np.mean(gt)), 2)
        res[ds] = ds_out
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 3: Pure-CPU Zero-2Wiki Passage F1 & Exact-Set EM Re-Analysis")
    ap.add_argument("--stage1-dir", type=Path, default=Path("results/stage1"))
    ap.add_argument("--stage2-dir", type=Path, default=Path("results/stage2"))
    ap.add_argument("--decoded-sft-dir", type=Path, default=Path("results/stage2/decoded_sft_0.8b_seed42"))
    ap.add_argument("--out-json", type=Path, default=Path("results/stage2/dev_f1_exact_set_summary.json"))
    args = ap.parse_args()

    arms: Dict[str, Any] = {}

    for mode_tag, sub in (("bs1", "eval"), ("bidir", "eval_bidir")):
        seed_entries: List[Dict[str, Any]] = []
        for sd in (42, 43, 44):
            entry = _evaluate_prob_model_dir(args.stage1_dir / f"scry_0.8b_qrepeat_seed{sd}", subdir=sub)
            if entry is not None:
                arms[f"scry_qrepeat_{mode_tag}_seed{sd}"] = entry
                seed_entries.append(entry)
        if seed_entries:
            arms[f"scry_qrepeat_{mode_tag}_3seed"] = _aggregate_3seed(seed_entries)

    for mode_tag, sub in (("bs1", "eval"), ("bidir", "eval_bidir")):
        entry = _evaluate_prob_model_dir(args.stage2_dir / "scry_0.8b_omni_seed42", subdir=sub)
        if entry is not None:
            arms[f"scry_omni_{mode_tag}_seed42"] = entry

    pce_seeds: List[Dict[str, Any]] = []
    for sd in (42, 43, 44):
        entry = _evaluate_prob_model_dir(args.stage1_dir / f"pairwise_ce_0.8b_seed{sd}", subdir="eval")
        if entry is not None:
            arms[f"pairwise_ce_seed{sd}"] = entry
            pce_seeds.append(entry)
    if pce_seeds:
        arms["pairwise_ce_3seed"] = _aggregate_3seed(pce_seeds)

    pce_omni = _evaluate_prob_model_dir(args.stage2_dir / "pairwise_ce_0.8b_omni_seed42", subdir="eval")
    if pce_omni is not None:
        arms["pairwise_ce_omni_seed42"] = pce_omni

    if args.decoded_sft_dir.exists():
        dsft = _evaluate_decoded_sft_dir(args.decoded_sft_dir)
        if dsft is not None:
            arms["decoded_sft_0_8b_seed42"] = dsft

    payload = {
        "analysis": "stage2_dev_passage_f1_and_exact_set_em",
        "zero_2wiki_calibration": True,
        "tau_f1_grid_size": int(len(TAU_F1_GRID)),
        "tau_f1_grid_range": [float(TAU_F1_GRID[0]), float(TAU_F1_GRID[-1])],
        "oof_folds": 5,
        "dev_only_lock_hygiene": {
            "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
            "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
            "reserve_half2_hits": 0,
            "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
            "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
            "swe_verified_minus_lite_hits": 0,
        },
        "arms": arms,
    }
    _write_json(args.out_json, payload)
    print(f"[Task 3 Complete] Wrote {len(arms)} arms -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
