from __future__ import annotations

import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from scry.data.adasparse import ADA_CFG, terms_from_kept
from scry.data.bm25 import FastSparseBM25, search_bm25_topL_scores
from scry.data.code_locks import assert_no_swe_sealed
from scry.data.locks import EXPECTED_RESERVE_HALF2_COUNT, EXPECTED_RESERVE_HALF2_SHA256, sha256_id_list
from scry.data.open_corpus import (
    DenseBGEM3Index,
    format_turn2_dense_query,
    run_turn2_bm25_union,
)
from scry.eval.answerer import evaluate_answerer_on_selections
from scry.eval.baselines import Frozen4BPrefillPredictor
from scry.eval.metrics import (
    compute_auroc,
    compute_chain_recall,
    compute_ece,
    select_dynamic_indices,
    select_topk_indices,
    summarize_latency_ms,
    summarize_regime_b_routing_curve,
)
from scry.eval.stage2_eval import (
    STAGE2_ANSWERER_REGISTRY,
    _compute_compression_ratios,
    _measure_base_header_toks,
    _write_json,
    load_stage2_frozen_answerer,
)


def _assert_sealed_ids(item_ids: Sequence[str], context: str, expect_full: bool = False) -> None:
    assert_no_swe_sealed(item_ids, context=context)
    if expect_full:
        if len(item_ids) != EXPECTED_RESERVE_HALF2_COUNT:
            raise RuntimeError(
                f"[{context}] Expected {EXPECTED_RESERVE_HALF2_COUNT} reserve_half2 items, got {len(item_ids)}"
            )
        actual_sha = sha256_id_list(list(item_ids))
        if actual_sha != EXPECTED_RESERVE_HALF2_SHA256:
            raise RuntimeError(
                f"[{context}] reserve_half2 SHA-256 mismatch: expected {EXPECTED_RESERVE_HALF2_SHA256}, got {actual_sha}"
            )


def bayes_prior_escalated(
    p_suff: Optional[float],
    tau_stop: float = 0.5,
    pi_live: float = 0.25,
    pi_cal: float = 0.50,
) -> bool:
    if p_suff is None:
        return True
    p_c = min(max(float(p_suff), 1e-6), 1.0 - 1e-6)
    logit_cal = math.log(p_c / (1.0 - p_c))
    shift = math.log((pi_live / (1.0 - pi_live)) / (pi_cal / (1.0 - pi_cal)))
    p_bayes = 1.0 / (1.0 + math.exp(-(logit_cal + shift)))
    return bool(p_bayes < float(tau_stop))


def evaluate_regime_b_sealed(
    predictor: Any,
    bank_pkg: Dict[str, Any],
    first_stage_top50: Sequence[Sequence[int]],
    retriever_name: str,
    bm25: FastSparseBM25,
    dense_index: Optional[DenseBGEM3Index] = None,
    bge_encoder: Optional[Any] = None,
    save_path: Optional[Path] = None,
    k_turn1: int = 20,
    k_turn2: int = 20,
    tau_sel: float = 0.5,
    tau_stop: float = 0.5,
    limit: Optional[int] = None,
    arm_name_override: Optional[str] = None,
    log_every: int = 250,
) -> Dict[str, Any]:
    meta = list(bank_pkg["meta"][:limit]) if limit else list(bank_pkg["meta"])
    top50 = list(first_stage_top50[: len(meta)])
    _assert_sealed_ids(
        [str(m["item_id"]) for m in meta],
        context=f"stage3_regime_b:{arm_name_override or getattr(predictor, 'name', 'router')}:{retriever_name}",
        expect_full=(limit is None),
    )

    bp: Sequence[str] = bank_pkg["bank_passages"]
    arm_name = arm_name_override or getattr(predictor, "name", type(predictor).__name__)
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for i, m in enumerate(meta):
        q = str(m["question"])
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        t1_pids = [int(x) for x in top50[i][:k_turn1]]
        t1_texts = [bp[pid] for pid in t1_pids]
        pool1_ceil = int(g1 in set(t1_pids) and g2 in set(t1_pids))

        pred1 = predictor.predict_pool(q, t1_texts, bm25=bm25)
        sc1 = [float(x) for x in pred1["scores"]]
        pr1 = [float(x) for x in pred1["probs"]] if pred1.get("probs") is not None else None
        if pred1.get("selected_dynamic") is not None and 2 <= len(pred1["selected_dynamic"]) <= 4:
            sel1_local = [int(x) for x in pred1["selected_dynamic"]]
        else:
            sel1_local = select_dynamic_indices(sc1, probs=pr1, tau_sel=tau_sel, min_k=2, max_k=4)
        sel1_pids = [t1_pids[j] for j in sel1_local]
        sel1_k4_pids = [t1_pids[j] for j in select_topk_indices(sc1, k=4)]
        t1_ch = int(g1 in set(sel1_pids) and g2 in set(sel1_pids))
        t1_k4_ch = int(g1 in set(sel1_k4_pids) and g2 in set(sel1_k4_pids))
        p_suff = float(pred1["p_sufficient"]) if pred1.get("p_sufficient") is not None else None
        bridge_terms = list(pred1.get("bridge_terms") or [])

        if not bridge_terms:
            t2_pool_pids = t1_pids
            sel2_pids = list(sel1_k4_pids)
            sel2_k4_pids = list(sel1_k4_pids)
            t2_ch = t1_k4_ch
            t2_k4_ch = t1_k4_ch
            pool2_ceil = pool1_ceil
            escalated = False
            final_pids = list(sel1_k4_pids)
            final_ch = t1_k4_ch
            t2_ret_ms = 0.0
            t2_lat_ms = 0.0
        else:
            keep_t1 = sel1_k4_pids[:4]
            keep_set = set(keep_t1)
            t_r0 = time.perf_counter()
            if retriever_name == "bge_m3" and dense_index is not None and bge_encoder is not None:
                q2_str = format_turn2_dense_query(q, bridge_terms)
                q2_vec = bge_encoder.encode_texts([q2_str], batch_size=1)
                t2_ids_batch, _ = dense_index.search_vectors_topk(q2_vec, k=k_turn2, exclude=[keep_t1])
                t2_pids = [int(x) for x in t2_ids_batch[0]]
            else:
                t2_pids, _ = run_turn2_bm25_union(
                    question=q,
                    turn1_pids=keep_t1,
                    bridge_terms=bridge_terms,
                    bm25=bm25,
                    k_turn2=k_turn2,
                )
            t2_ret_ms = 1000.0 * (time.perf_counter() - t_r0)

            t2_pool_pids = list(keep_t1) + [d for d in t2_pids if d not in keep_set][: max(0, k_turn1 - len(keep_t1))]
            for d in t1_pids:
                if len(t2_pool_pids) >= k_turn1:
                    break
                if d not in set(t2_pool_pids):
                    t2_pool_pids.append(d)

            t2_texts = [bp[pid] for pid in t2_pool_pids]
            pred2 = predictor.predict_pool(q, t2_texts, bm25=bm25)
            sc2 = [float(x) for x in pred2["scores"]]
            pr2 = [float(x) for x in pred2["probs"]] if pred2.get("probs") is not None else None
            if pred2.get("selected_dynamic") is not None and 2 <= len(pred2["selected_dynamic"]) <= 4:
                sel2_local = [int(x) for x in pred2["selected_dynamic"]]
            else:
                sel2_local = select_dynamic_indices(sc2, probs=pr2, tau_sel=tau_sel, min_k=2, max_k=4)
            sel2_pids = [t2_pool_pids[j] for j in sel2_local]
            sel2_k4_pids = [t2_pool_pids[j] for j in select_topk_indices(sc2, k=4)]
            t2_ch = int(g1 in set(sel2_pids) and g2 in set(sel2_pids))
            t2_k4_ch = int(g1 in set(sel2_k4_pids) and g2 in set(sel2_k4_pids))
            pool2_ceil = int(g1 in set(t2_pool_pids) and g2 in set(t2_pool_pids))
            escalated = bool(p_suff is None or p_suff < tau_stop)
            final_pids = sel2_pids if escalated else sel1_pids
            final_ch = t2_ch if escalated else t1_ch
            t2_lat_ms = float(pred2["latency_ms"]) if pred2.get("latency_ms") is not None else 0.0

        records.append(
            {
                "item_id": str(m["item_id"]),
                "gold_bank_pair": [g1, g2],
                "turn1_pool_ceiling": pool1_ceil,
                "turn2_pool_ceiling": pool2_ceil,
                "p_sufficient": (round(p_suff, 6) if p_suff is not None else None),
                "escalated_at_tau_stop": escalated,
                "escalated_at_bayes_pi025": bayes_prior_escalated(p_suff, tau_stop=tau_stop, pi_live=0.25, pi_cal=0.50),
                "bridge_terms": [[str(w), round(float(wt), 5)] for w, wt in bridge_terms[:8]],
                "turn1_selected_pids": sel1_pids,
                "turn1_k4_pids": sel1_k4_pids,
                "turn2_selected_pids": sel2_pids,
                "turn2_k4_pids": sel2_k4_pids,
                "final_selected_pids": final_pids,
                "turn1_chain_hit": t1_ch,
                "turn1_k4_chain_hit": t1_k4_ch,
                "turn2_chain_hit": t2_ch,
                "turn2_k4_chain_hit": t2_k4_ch,
                "final_chain_hit": final_ch,
                "turn1_latency_ms": (
                    round(float(pred1["latency_ms"]), 3) if pred1.get("latency_ms") is not None else None
                ),
                "turn2_retrieval_ms": round(float(t2_ret_ms), 3),
                "turn2_latency_ms": round(float(t2_lat_ms), 3),
            }
        )
        if log_every > 0 and ((i + 1) % log_every == 0 or (i + 1) == len(meta)):
            print(
                f"  [Stage-3 Sealed {retriever_name} | {arm_name}] {i + 1}/{len(meta)} "
                f"T1={100.0 * np.mean([r['turn1_chain_hit'] for r in records]):.2f}% "
                f"T2_all={100.0 * np.mean([r['turn2_chain_hit'] for r in records]):.2f}% "
                f"Fin={100.0 * np.mean([r['final_chain_hit'] for r in records]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    routing_summary = summarize_regime_b_routing_curve(records)
    bayes_ch = [
        int(r["turn2_chain_hit"]) if r["escalated_at_bayes_pi025"] else int(r["turn1_chain_hit"])
        for r in records
    ]
    summary: Dict[str, Any] = {
        "n": len(records),
        "retriever": retriever_name,
        "turn1_pool_ceiling_pct": round(100.0 * float(np.mean([r["turn1_pool_ceiling"] for r in records])), 3),
        "turn2_pool_ceiling_pct": round(100.0 * float(np.mean([r["turn2_pool_ceiling"] for r in records])), 3),
        "turn1_chain_pct": round(100.0 * float(np.mean([r["turn1_chain_hit"] for r in records])), 3),
        "turn1_k4_chain_pct": round(100.0 * float(np.mean([r["turn1_k4_chain_hit"] for r in records])), 3),
        "turn2_chain_pct": round(100.0 * float(np.mean([r["turn2_chain_hit"] for r in records])), 3),
        "turn2_k4_chain_pct": round(100.0 * float(np.mean([r["turn2_k4_chain_hit"] for r in records])), 3),
        "final_chain_pct": round(100.0 * float(np.mean([r["final_chain_hit"] for r in records])), 3),
        "bayes_pi025_chain_pct": round(100.0 * float(np.mean(bayes_ch)), 3),
        "escalation_rate_pct": round(100.0 * float(np.mean([int(r["escalated_at_tau_stop"]) for r in records])), 3),
        "bayes_pi025_escalation_rate_pct": round(
            100.0 * float(np.mean([int(r["escalated_at_bayes_pi025"]) for r in records])), 3
        ),
        "mean_selected_k_t2": round(float(np.mean([len(r["turn2_selected_pids"]) for r in records])), 3),
        "mean_selected_k_final": round(float(np.mean([len(r["final_selected_pids"]) for r in records])), 3),
        "routing_curve": routing_summary,
    }
    t1_lats = [r["turn1_latency_ms"] for r in records if r.get("turn1_latency_ms") is not None]
    if t1_lats:
        summary["turn1_latency_ms"] = summarize_latency_ms(t1_lats)
    t2_rets = [r["turn2_retrieval_ms"] for r in records if r.get("turn2_retrieval_ms") is not None and r["turn2_retrieval_ms"] > 0]
    if t2_rets:
        summary["turn2_retrieval_ms"] = summarize_latency_ms(t2_rets)

    payload = {
        "evaluation": "stage3_sealed_regime_b",
        "arm": arm_name,
        "dataset": "2wiki_reserve_half2",
        "retriever": retriever_name,
        "tau_sel": float(tau_sel),
        "tau_stop": float(tau_stop),
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_jina_2round_naive_prf_sealed(
    jina_predictor: Any,
    bank_pkg: Dict[str, Any],
    first_stage_top50: Sequence[Sequence[int]],
    bm25: FastSparseBM25,
    save_path: Optional[Path] = None,
    k_turn1: int = 20,
    k_turn2: int = 20,
    limit: Optional[int] = None,
    log_every: int = 250,
) -> Dict[str, Any]:
    meta = list(bank_pkg["meta"][:limit]) if limit else list(bank_pkg["meta"])
    top50 = list(first_stage_top50[: len(meta)])
    _assert_sealed_ids(
        [str(m["item_id"]) for m in meta],
        context="stage3_jina_2round_naive_prf",
        expect_full=(limit is None),
    )

    bp: Sequence[str] = bank_pkg["bank_passages"]
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for i, m in enumerate(meta):
        q = str(m["question"])
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        t1_pids = [int(x) for x in top50[i][:k_turn1]]
        t1_texts = [bp[pid] for pid in t1_pids]
        pool1_ceil = int(g1 in set(t1_pids) and g2 in set(t1_pids))

        pred1 = jina_predictor.predict_pool(q, t1_texts)
        sc1 = [float(x) for x in pred1["scores"]]
        keep_t1 = [t1_pids[j] for j in select_topk_indices(sc1, k=4)]
        keep_set = set(keep_t1)
        t1_ch = int(g1 in keep_set and g2 in keep_set)

        top1_passage = bp[keep_t1[0]]
        prf_query = f"{q} {top1_passage}"
        t_r0 = time.perf_counter()
        t2_hits = bm25.search_text_topk(prf_query, k=k_turn2, exclude=keep_t1)
        t2_ret_ms = 1000.0 * (time.perf_counter() - t_r0)

        t2_pool_pids = list(keep_t1) + [int(d) for d in t2_hits if int(d) not in keep_set][: max(0, k_turn1 - len(keep_t1))]
        for d in t1_pids:
            if len(t2_pool_pids) >= k_turn1:
                break
            if d not in set(t2_pool_pids):
                t2_pool_pids.append(d)

        pool2_ceil = int(g1 in set(t2_pool_pids) and g2 in set(t2_pool_pids))
        t2_texts = [bp[pid] for pid in t2_pool_pids]
        pred2 = jina_predictor.predict_pool(q, t2_texts)
        sc2 = [float(x) for x in pred2["scores"]]
        sel2_pids = [t2_pool_pids[j] for j in select_topk_indices(sc2, k=4)]
        t2_ch = int(g1 in set(sel2_pids) and g2 in set(sel2_pids))

        records.append(
            {
                "item_id": str(m["item_id"]),
                "gold_bank_pair": [g1, g2],
                "turn1_pool_ceiling": pool1_ceil,
                "turn2_pool_ceiling": pool2_ceil,
                "turn1_selected_pids": keep_t1,
                "turn2_selected_pids": sel2_pids,
                "final_selected_pids": sel2_pids,
                "turn1_chain_hit": t1_ch,
                "turn2_chain_hit": t2_ch,
                "final_chain_hit": t2_ch,
                "escalated_at_tau_stop": True,
                "turn1_latency_ms": round(float(pred1.get("latency_ms") or 0.0), 3),
                "turn2_retrieval_ms": round(float(t2_ret_ms), 3),
                "turn2_latency_ms": round(float(pred2.get("latency_ms") or 0.0), 3),
            }
        )
        if log_every > 0 and ((i + 1) % log_every == 0 or (i + 1) == len(meta)):
            print(
                f"  [Stage-3 2-Round Naive-PRF jina-v3] {i + 1}/{len(meta)} "
                f"T1={100.0 * np.mean([r['turn1_chain_hit'] for r in records]):.2f}% "
                f"T2_ceil={100.0 * np.mean([r['turn2_pool_ceiling'] for r in records]):.2f}% "
                f"T2={100.0 * np.mean([r['turn2_chain_hit'] for r in records]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    summary = {
        "n": len(records),
        "retriever": "bm25",
        "turn1_pool_ceiling_pct": round(100.0 * float(np.mean([r["turn1_pool_ceiling"] for r in records])), 3),
        "turn2_pool_ceiling_pct": round(100.0 * float(np.mean([r["turn2_pool_ceiling"] for r in records])), 3),
        "turn1_chain_pct": round(100.0 * float(np.mean([r["turn1_chain_hit"] for r in records])), 3),
        "turn2_chain_pct": round(100.0 * float(np.mean([r["turn2_chain_hit"] for r in records])), 3),
        "final_chain_pct": round(100.0 * float(np.mean([r["final_chain_hit"] for r in records])), 3),
        "mean_selected_k_t2": 4.0,
        "mean_selected_k_final": 4.0,
        "turn1_latency_ms": summarize_latency_ms([r["turn1_latency_ms"] for r in records]),
        "turn2_retrieval_ms": summarize_latency_ms([r["turn2_retrieval_ms"] for r in records]),
        "turn2_latency_ms": summarize_latency_ms([r["turn2_latency_ms"] for r in records]),
    }
    payload = {
        "evaluation": "stage3_sealed_regime_b",
        "arm": "jina_reranker_v3_2round_prf",
        "dataset": "2wiki_reserve_half2",
        "retriever": "bm25",
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_frozen_4b_wave3_adasparse_sealed(
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    first_stage_top50: Sequence[Sequence[int]],
    device: str,
    save_path: Optional[Path] = None,
    limit: Optional[int] = None,
    log_every: int = 250,
) -> Dict[str, Any]:
    meta = list(bank_pkg["meta"][:limit]) if limit else list(bank_pkg["meta"])
    top50 = list(first_stage_top50[: len(meta)])
    _assert_sealed_ids(
        [str(m["item_id"]) for m in meta],
        context="stage3_frozen_4b_wave3_adasparse",
        expect_full=(limit is None),
    )

    bp = bank_pkg["bank_passages"]
    pred4b = Frozen4BPrefillPredictor(device=device, mode="frozen_b2")
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for i, m in enumerate(meta):
        q = str(m["question"])
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        p1_pair = [int(top50[i][0]), int(top50[i][1])]
        kept, ms = pred4b.extract_wave3_adasparse_2passage(q, bp[p1_pair[0]], bp[p1_pair[1]], bm25=bm25)
        tw = terms_from_kept(q, kept, beta=float(ADA_CFG["beta_sparse"]))
        t_r0 = time.perf_counter()
        res = search_bm25_topL_scores(bm25, tw, L=20, exclude=p1_pair)
        p2_pair = [int(d) for d, _ in res[:2]]
        if len(p2_pair) < 2:
            p2_pair = [int(d) for d in bm25.search_text_topk(q, k=2, exclude=p1_pair)]
        t2_ret_ms = 1000.0 * (time.perf_counter() - t_r0)
        u4 = p1_pair + p2_pair
        u4_set = set(u4)
        ch = int(g1 in u4_set and g2 in u4_set)
        records.append(
            {
                "item_id": str(m["item_id"]),
                "gold_bank_pair": [g1, g2],
                "p1_pids": p1_pair,
                "p2_pids": p2_pair,
                "turn1_selected_pids": p1_pair,
                "turn2_selected_pids": u4,
                "final_selected_pids": u4,
                "turn1_chain_hit": int(g1 in set(p1_pair) and g2 in set(p1_pair)),
                "turn2_chain_hit": ch,
                "final_chain_hit": ch,
                "escalated_at_tau_stop": True,
                "bridge_terms": [[str(w), round(float(wt), 5)] for w, wt in kept],
                "turn1_latency_ms": round(float(ms), 3),
                "turn2_retrieval_ms": round(float(t2_ret_ms), 3),
                "turn2_latency_ms": 0.0,
            }
        )
        if log_every > 0 and ((i + 1) % log_every == 0 or (i + 1) == len(meta)):
            print(
                f"  [Stage-3 Frozen 4B Wave-3 AdaSparse] {i + 1}/{len(meta)} "
                f"chain={100.0 * np.mean([r['final_chain_hit'] for r in records]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    summary = {
        "n": len(records),
        "retriever": "bm25",
        "turn1_chain_pct": round(100.0 * float(np.mean([r["turn1_chain_hit"] for r in records])), 3),
        "turn2_chain_pct": round(100.0 * float(np.mean([r["turn2_chain_hit"] for r in records])), 3),
        "final_chain_pct": round(100.0 * float(np.mean([r["final_chain_hit"] for r in records])), 3),
        "mean_selected_k_t2": 4.0,
        "mean_selected_k_final": 4.0,
        "turn1_latency_ms": summarize_latency_ms([r["turn1_latency_ms"] for r in records]),
        "turn2_retrieval_ms": summarize_latency_ms([r["turn2_retrieval_ms"] for r in records]),
    }
    payload = {
        "evaluation": "stage3_sealed_regime_b",
        "arm": "frozen_4b_wave3_adasparse",
        "dataset": "2wiki_reserve_half2",
        "retriever": "bm25",
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    del pred4b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def evaluate_order_invariance_sealed(
    predictor: Any,
    items: Sequence[Dict[str, Any]],
    n_shuffles: int = 3,
    seed: int = 20260701,
    save_path: Optional[Path] = None,
    arm_name_override: Optional[str] = None,
) -> Dict[str, Any]:
    _assert_sealed_ids([str(it["item_id"]) for it in items], context="stage3_order_invariance", expect_full=False)
    arm_name = arm_name_override or getattr(predictor, "name", type(predictor).__name__)
    rng = random.Random(int(seed))
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    ba_hits: List[int] = []
    ab_hits: List[int] = []

    for it in items:
        q = str(it["question"])
        cands = it["candidates"]
        n_c = len(cands)
        gold_set = set(int(x) for x in it["gold_indices"])
        k_gold = max(1, len(gold_set))
        hop_order = [int(x) for x in (it.get("gold_hop_order") or [])]

        shuf_hits: List[int] = []
        shuf_sets: List[Tuple[int, ...]] = []
        for _ in range(n_shuffles):
            perm = list(range(n_c))
            rng.shuffle(perm)
            inv = {orig: new_i for new_i, orig in enumerate(perm)}
            perm_cands = [str(cands[orig]["formatted"]) for orig in perm]
            out = predictor.predict_pool(q, perm_cands)
            scores = [float(x) for x in out["scores"]]
            sel_perm = select_topk_indices(scores, k=k_gold)
            sel_orig = tuple(sorted(perm[j] for j in sel_perm))
            hit = compute_chain_recall(list(sel_orig), list(gold_set))
            shuf_hits.append(int(hit))
            shuf_sets.append(sel_orig)
            if len(hop_order) >= 2:
                if inv[hop_order[0]] < inv[hop_order[-1]]:
                    ba_hits.append(int(hit))
                else:
                    ab_hits.append(int(hit))

        hit_flip = int(len(set(shuf_hits)) > 1)
        set_flip = int(len(set(shuf_sets)) > 1)
        records.append(
            {
                "item_id": str(it["item_id"]),
                "shuf_hits": shuf_hits,
                "hit_flip": hit_flip,
                "set_flip": set_flip,
            }
        )

    ba_pct = round(100.0 * float(np.mean(ba_hits)), 3) if ba_hits else 0.0
    ab_pct = round(100.0 * float(np.mean(ab_hits)), 3) if ab_hits else 0.0
    summary = {
        "n": len(records),
        "n_shuffles": int(n_shuffles),
        "hit_flip_rate_pct": round(100.0 * float(np.mean([r["hit_flip"] for r in records])), 3) if records else 0.0,
        "set_flip_rate_pct": round(100.0 * float(np.mean([r["set_flip"] for r in records])), 3) if records else 0.0,
        "bridge_before_answer_pct": ba_pct,
        "answer_before_bridge_pct": ab_pct,
        "abs_directional_gap_pp": round(abs(ba_pct - ab_pct), 3),
    }
    payload = {
        "evaluation": "stage3_order_invariance",
        "arm": arm_name,
        "dataset": "2wiki_reserve_half2",
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_controlled_sufficiency_sealed(
    predictor: Any,
    suff_items: Sequence[Dict[str, Any]],
    save_path: Optional[Path] = None,
    arm_name_override: Optional[str] = None,
) -> Dict[str, Any]:
    _assert_sealed_ids([str(it["item_id"]) for it in suff_items], context="stage3_controlled_sufficiency", expect_full=False)
    arm_name = arm_name_override or getattr(predictor, "name", type(predictor).__name__)
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    labels: List[int] = []
    probs: List[float] = []

    for it in suff_items:
        out = predictor.predict_pool(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]])
        p = float(out.get("p_sufficient") if out.get("p_sufficient") is not None else 0.5)
        lbl = int(it["sufficient"])
        labels.append(lbl)
        probs.append(p)
        records.append(
            {
                "item_id": str(it["item_id"]),
                "sufficient": lbl,
                "dropout_mode": str(it.get("dropout_mode", "")),
                "p_sufficient": round(p, 6),
                "suff_logit": (round(float(out["suff_logit"]), 6) if out.get("suff_logit") is not None else None),
            }
        )

    summary = {
        "n": len(records),
        "auroc": round(float(compute_auroc(labels, probs)), 4) if records else 0.0,
        "ece": round(float(compute_ece(labels, probs)["ece"]), 4) if records else 0.0,
        "positive_rate": round(float(np.mean(labels)), 4) if labels else 0.0,
    }
    payload = {
        "evaluation": "stage3_controlled_sufficiency",
        "arm": arm_name,
        "dataset": "2wiki_reserve_half2_suff",
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_sealed_answerer_raw(
    answerer_tag: str,
    item_ids: Sequence[str],
    questions: Sequence[str],
    aliases_list: Sequence[Sequence[str]],
    passages_list: Sequence[Sequence[str]],
    chain_hits: Sequence[int],
    arm_name: str,
    dataset_name: str,
    device: torch.device,
    save_path: Optional[Path] = None,
    batch_size: int = 64,
    router_latencies_ms: Optional[Sequence[Optional[float]]] = None,
    stuffing_ref: Optional[Dict[str, float]] = None,
    stuffing_refs: Optional[Dict[str, Dict[str, float]]] = None,
    loaded_model_tok: Optional[Tuple[Any, Any]] = None,
    max_prompt_len: int = 8192,
) -> Dict[str, Any]:
    _assert_sealed_ids(item_ids, context=f"stage3_ans:{answerer_tag}:{dataset_name}:{arm_name}", expect_full=False)
    model_id = STAGE2_ANSWERER_REGISTRY.get(answerer_tag, answerer_tag)
    t0 = time.time()

    if loaded_model_tok is not None:
        model, tok = loaded_model_tok
    else:
        model, tok, _ = load_stage2_frozen_answerer(answerer_tag, device=device)
    eval_dev = device
    try:
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        if emb is not None and hasattr(emb, "weight") and emb.weight.device.type != "meta":
            eval_dev = emb.weight.device
    except Exception:
        pass

    base_hdr_toks = _measure_base_header_toks(tok, model_id, questions)
    ans_rows = evaluate_answerer_on_selections(
        model=model,
        tok=tok,
        model_id=model_id,
        questions=questions,
        aliases_list=aliases_list,
        selected_passages_list=passages_list,
        device=eval_dev,
        batch_size=batch_size,
        max_prompt_len=max_prompt_len,
    )
    records: List[Dict[str, Any]] = []
    for idx, (iid, ps, ch, ar, bht) in enumerate(zip(item_ids, passages_list, chain_hits, ans_rows, base_hdr_toks)):
        r_ms = float(router_latencies_ms[idx]) if (router_latencies_ms and router_latencies_ms[idx] is not None) else 0.0
        a_ms = float(ar.get("answerer_ms") or 0.0)
        ar_out = dict(ar)
        ar_out["base_header_toks"] = int(bht)
        ar_out["net_passage_toks"] = max(0, int(ar["prompt_toks"]) - int(bht))
        records.append(
            {
                "item_id": str(iid),
                "dataset": dataset_name,
                "n_hops": 2,
                "n_selected": len(ps),
                "chain_hit": int(ch),
                "router_ms": round(r_ms, 3),
                "total_ms": round(r_ms + a_ms, 3),
                **ar_out,
            }
        )

    mean_n_sel = round(float(np.mean([r["n_selected"] for r in records])), 3) if records else 0.0
    mean_toks = round(float(np.mean([r["prompt_toks"] for r in records])), 1) if records else 0.0
    mean_net_toks = round(float(np.mean([r["net_passage_toks"] for r in records])), 1) if records else 0.0
    primary_ratios = _compute_compression_ratios(mean_n_sel, mean_toks, mean_net_toks, stuffing_ref)
    compression_by_ref: Dict[str, Dict[str, Optional[float]]] = {}
    if stuffing_refs:
        for rk, rv in stuffing_refs.items():
            compression_by_ref[str(rk)] = _compute_compression_ratios(mean_n_sel, mean_toks, mean_net_toks, rv)

    summary: Dict[str, Any] = {
        "n": len(records),
        "answerer_tag": answerer_tag,
        "answerer_model_id": model_id,
        "dataset": dataset_name,
        "arm": arm_name,
        "chain_in_ctx_pct": round(100.0 * float(np.mean([r["chain_hit"] for r in records])), 3) if records else 0.0,
        "e2e_em_pct": round(100.0 * float(np.mean([r["em_hit"] for r in records])), 3) if records else 0.0,
        "e2e_f1_pct": round(100.0 * float(np.mean([r["f1"] for r in records])), 3) if records else 0.0,
        "mean_n_selected": mean_n_sel,
        "mean_prompt_toks": mean_toks,
        "mean_net_passage_toks": mean_net_toks,
        "passage_compression_vs_stuffing_x": primary_ratios["passage_x"],
        "total_token_compression_vs_stuffing_x": primary_ratios["total_token_x"],
        "net_passage_token_compression_vs_stuffing_x": primary_ratios["net_passage_token_x"],
        "compression_by_ref": compression_by_ref,
        "mean_router_ms": round(float(np.mean([r["router_ms"] for r in records])), 3) if records else 0.0,
        "mean_answerer_ms": round(float(np.mean([r["answerer_ms"] for r in records])), 3) if records else 0.0,
        "mean_total_ms": round(float(np.mean([r["total_ms"] for r in records])), 3) if records else 0.0,
    }
    payload = {
        "evaluation": "stage3_sealed_answerer",
        "answerer_tag": answerer_tag,
        "answerer_model_id": model_id,
        "dataset": dataset_name,
        "arm": arm_name,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_sealed_answerer_on_routed(
    answerer_tag: str,
    bank_pkg: Dict[str, Any],
    routed_payload: Dict[str, Any],
    op_kind: str,
    full_arm_name: str,
    retriever_name: str,
    device: torch.device,
    save_path: Optional[Path] = None,
    batch_size: int = 64,
    stuffing_ref: Optional[Dict[str, float]] = None,
    stuffing_refs: Optional[Dict[str, Dict[str, float]]] = None,
    loaded_model_tok: Optional[Tuple[Any, Any]] = None,
) -> Dict[str, Any]:
    r_items = routed_payload["items"]
    meta = bank_pkg["meta"][: len(r_items)]
    bp = bank_pkg["bank_passages"]
    tau_stop_id = float(routed_payload.get("tau_stop") if routed_payload.get("tau_stop") is not None else 0.5)
    iids = [str(m["item_id"]) for m in meta]
    _assert_sealed_ids(iids, context=f"stage3_answerer:{answerer_tag}:{retriever_name}:{full_arm_name}")

    qs = [str(m["question"]) for m in meta]
    als = [list(m.get("aliases") or [m["answer"]]) for m in meta]
    ps_l: List[List[str]] = []
    ch_l: List[int] = []
    r_lats: List[Optional[float]] = []

    for m, r in zip(meta, r_items):
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        t1_lat = float(r.get("turn1_latency_ms") or 0.0)
        t2_ret = float(r.get("turn2_retrieval_ms") or 0.0)
        t2_lat = float(r.get("turn2_latency_ms") or 0.0)
        if op_kind == "t2":
            pids = r["turn2_selected_pids"]
            r_lats.append(t1_lat + t2_ret + t2_lat)
        elif op_kind == "bayes":
            esc = bayes_prior_escalated(r.get("p_sufficient"), tau_stop=tau_stop_id, pi_live=0.25, pi_cal=0.50)
            pids = r["turn2_selected_pids"] if esc else r["turn1_selected_pids"]
            r_lats.append(t1_lat + ((t2_ret + t2_lat) if esc else 0.0))
        else:
            pids = r["final_selected_pids"]
            esc = bool(r.get("escalated_at_tau_stop", False))
            r_lats.append(t1_lat + ((t2_ret + t2_lat) if esc else 0.0))
        ps_l.append([bp[int(pid)] for pid in pids])
        s_p = set(int(x) for x in pids)
        ch_l.append(int(g1 in s_p and g2 in s_p))

    return evaluate_sealed_answerer_raw(
        answerer_tag=answerer_tag,
        item_ids=iids,
        questions=qs,
        aliases_list=als,
        passages_list=ps_l,
        chain_hits=ch_l,
        arm_name=full_arm_name,
        dataset_name=f"reserve_half2_{retriever_name}",
        device=device,
        save_path=save_path,
        batch_size=batch_size,
        router_latencies_ms=r_lats,
        stuffing_ref=stuffing_ref,
        stuffing_refs=stuffing_refs,
        loaded_model_tok=loaded_model_tok,
        max_prompt_len=8192,
    )
