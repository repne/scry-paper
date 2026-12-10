from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import torch

from scry.data.bm25 import FastSparseBM25
from scry.data.locks import assert_no_reserve_half2, assert_pool_no_reserve_half2
from scry.data.open_corpus import (
    DenseBGEM3Index,
    format_turn2_dense_query,
    get_2wiki_dev_slice,
    run_turn2_bm25_union,
)
from scry.data.pools import build_controlled_sufficiency_eval_pool
from scry.eval.answerer import evaluate_answerer_on_selections
from scry.eval.metrics import (
    compute_chain_recall,
    compute_final_hop_hit,
    compute_fractional_gold_recall,
    select_dynamic_indices,
    select_topk_indices,
    summarize_latency_ms,
    summarize_order_invariance,
    summarize_regime_a_records,
    summarize_regime_b_routing_curve,
    summarize_sufficiency_records,
)


class ControllerPredictor(Protocol):
    name: str

    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        ...


def _item_direction(gold_hop_order: Sequence[int]) -> Optional[str]:
    if len(gold_hop_order) < 2:
        return None
    h_first = int(gold_hop_order[0])
    h_last = int(gold_hop_order[-1])
    if h_first == h_last:
        return None
    return "bridge_before_answer" if h_first < h_last else "answer_before_bridge"


def _write_json(path: Optional[Path], payload: Dict[str, Any]) -> None:
    if path is None:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def evaluate_regime_a(
    predictor: ControllerPredictor,
    items: Sequence[Dict[str, Any]],
    save_path: Optional[Path] = None,
    tau_sel: float = 0.5,
    bm25: Optional[FastSparseBM25] = None,
    answerer_model: Any = None,
    answerer_tok: Any = None,
    answerer_model_id: str = "",
    answerer_device: Optional[torch.device] = None,
    answerer_batch_size: int = 16,
    answerer_use_mode: str = "dynamic",
    log_every: int = 250,
) -> Dict[str, Any]:
    assert_pool_no_reserve_half2(items, context=f"regime_a:{predictor.name}")
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    sel_passages_for_ans: List[List[str]] = []

    for idx, it in enumerate(items):
        cand_strs = [str(c["formatted"]) for c in it["candidates"]]
        pred = predictor.predict_pool(str(it["question"]), cand_strs, bm25=bm25)
        scores = [float(x) for x in pred["scores"]]
        probs = [float(x) for x in pred["probs"]] if pred.get("probs") is not None else None

        k_gold = max(1, len(it["gold_indices"]))
        sel_kg = select_topk_indices(scores, k=k_gold)
        sel_k4 = select_topk_indices(scores, k=4)
        if pred.get("selected_dynamic") is not None and 2 <= len(pred["selected_dynamic"]) <= 4:
            sel_dyn = [int(x) for x in pred["selected_dynamic"]]
        else:
            sel_dyn = select_dynamic_indices(scores, probs=probs, tau_sel=tau_sel, min_k=2, max_k=4)

        ch_kg = compute_chain_recall(sel_kg, it["gold_indices"])
        ch_k4 = compute_chain_recall(sel_k4, it["gold_indices"])
        ch_dyn = compute_chain_recall(sel_dyn, it["gold_indices"])
        gold_hop_order = [int(x) for x in (it.get("gold_hop_order") or [])]

        rec: Dict[str, Any] = {
            "item_id": str(it["item_id"]),
            "dataset": str(it["dataset"]),
            "n_hops": int(it["n_hops"]),
            "gold_indices": [int(x) for x in it["gold_indices"]],
            "gold_hop_order": gold_hop_order,
            "direction": _item_direction(gold_hop_order),
            "scores": [round(s, 5) for s in scores],
            "probs": [round(p, 5) for p in probs] if probs is not None else None,
            "selected_k_gold": sel_kg,
            "selected_k4": sel_k4,
            "selected_dynamic": sel_dyn,
            "chain_hit_k_gold": int(ch_kg),
            "chain_hit_k4": int(ch_k4),
            "chain_hit_dynamic": int(ch_dyn),
            "fractional_gold_recall_k_gold": round(compute_fractional_gold_recall(sel_kg, it["gold_indices"]), 6),
            "fractional_gold_recall_k4": round(compute_fractional_gold_recall(sel_k4, it["gold_indices"]), 6),
            "fractional_gold_recall_dynamic": round(compute_fractional_gold_recall(sel_dyn, it["gold_indices"]), 6),
            "final_hop_hit_k_gold": compute_final_hop_hit(sel_kg, gold_hop_order),
            "final_hop_hit_k4": compute_final_hop_hit(sel_k4, gold_hop_order),
            "final_hop_hit_dynamic": compute_final_hop_hit(sel_dyn, gold_hop_order),
            "p_sufficient": (round(float(pred["p_sufficient"]), 5) if pred.get("p_sufficient") is not None else None),
            "latency_ms": (round(float(pred["latency_ms"]), 3) if pred.get("latency_ms") is not None else None),
        }
        if "title_disjoint_hotpot" in (it.get("meta") or {}):
            rec["title_disjoint_hotpot"] = bool(it["meta"]["title_disjoint_hotpot"])
        if "decoded_tokens" in pred:
            rec["decoded_tokens"] = int(pred["decoded_tokens"])
        records.append(rec)

        if answerer_use_mode == "k4":
            use_idxs = sel_k4
        elif answerer_use_mode == "k_gold":
            use_idxs = sel_kg
        else:
            use_idxs = sel_dyn
        sel_passages_for_ans.append([cand_strs[i] for i in use_idxs])

        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(items)):
            print(
                f"  [Regime A | {predictor.name}] {idx + 1}/{len(items)} "
                f"k_gold={100.0 * np.mean([r['chain_hit_k_gold'] for r in records]):.2f}% "
                f"k4={100.0 * np.mean([r['chain_hit_k4'] for r in records]):.2f}% "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    if answerer_model is not None and answerer_tok is not None and answerer_device is not None:
        ans_rows = evaluate_answerer_on_selections(
            model=answerer_model,
            tok=answerer_tok,
            model_id=answerer_model_id,
            questions=[str(it["question"]) for it in items],
            aliases_list=[list(it.get("aliases") or [it["answer"]]) for it in items],
            selected_passages_list=sel_passages_for_ans,
            device=answerer_device,
            batch_size=answerer_batch_size,
        )
        for rec, ar in zip(records, ans_rows):
            rec.update(ar)

    summary = summarize_regime_a_records(records)
    payload = {
        "arm": predictor.name,
        "regime": "A",
        "dataset": str(items[0]["dataset"]) if items else "",
        "tau_sel": float(tau_sel),
        "answerer_model_id": answerer_model_id or None,
        "answerer_use_mode": answerer_use_mode if answerer_model is not None else None,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_order_invariance(
    predictor: ControllerPredictor,
    items: Sequence[Dict[str, Any]],
    save_path: Optional[Path] = None,
    seeds: Sequence[int] = (101, 202, 303),
    bm25: Optional[FastSparseBM25] = None,
) -> Dict[str, Any]:
    assert_pool_no_reserve_half2(items, context=f"order_invariance:{predictor.name}")
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for it in items:
        iid = str(it["item_id"])
        orig_cands = list(it["candidates"])
        k_gold = max(1, len(it["gold_indices"]))
        shuf_entries: List[Dict[str, Any]] = []
        for s_idx, sd in enumerate(seeds):
            perm = list(range(len(orig_cands)))
            h = hashlib.sha256(f"shuf:{sd}:{iid}".encode("utf-8")).hexdigest()
            random.Random(int(h[:16], 16)).shuffle(perm)
            perm_cands = [orig_cands[i] for i in perm]
            cand_strs = [str(c["formatted"]) for c in perm_cands]
            gold_idxs = [i for i, c in enumerate(perm_cands) if c.get("is_gold")]
            gold_hops = sorted(
                ((int(c["hop_idx"]), i) for i, c in enumerate(perm_cands) if c.get("is_gold") and c.get("hop_idx") is not None),
                key=lambda x: x[0],
            )
            gold_hop_order = [i for _, i in gold_hops]

            pred = predictor.predict_pool(str(it["question"]), cand_strs, bm25=bm25)
            scores = [float(x) for x in pred["scores"]]
            sel_kg = select_topk_indices(scores, k=k_gold)
            sel_k4 = select_topk_indices(scores, k=4)
            shuf_entries.append(
                {
                    "seed": int(sd),
                    "direction": _item_direction(gold_hop_order),
                    "selected_k_gold_cids": [str(perm_cands[i]["cid"]) for i in sel_kg],
                    "selected_k4_cids": [str(perm_cands[i]["cid"]) for i in sel_k4],
                    "chain_hit_k_gold": compute_chain_recall(sel_kg, gold_idxs),
                    "chain_hit_k4": compute_chain_recall(sel_k4, gold_idxs),
                }
            )
        records.append(
            {
                "item_id": iid,
                "dataset": str(it["dataset"]),
                "n_hops": int(it["n_hops"]),
                "shuffles": shuf_entries,
            }
        )

    summary = summarize_order_invariance(records)
    payload = {
        "arm": predictor.name,
        "evaluation": "order_invariance_3shuffle",
        "seeds": [int(s) for s in seeds],
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_controlled_sufficiency(
    predictor: ControllerPredictor,
    items: Sequence[Dict[str, Any]],
    save_path: Optional[Path] = None,
    seed: int = 12345,
    already_controlled: bool = False,
    bm25: Optional[FastSparseBM25] = None,
) -> Dict[str, Any]:
    assert_pool_no_reserve_half2(items, context=f"controlled_sufficiency:{predictor.name}")
    eval_items = list(items) if already_controlled else build_controlled_sufficiency_eval_pool(items, seed=seed, target_k=20)
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for it in eval_items:
        cand_strs = [str(c["formatted"]) for c in it["candidates"]]
        pred = predictor.predict_pool(str(it["question"]), cand_strs, bm25=bm25)
        rec: Dict[str, Any] = {
            "item_id": str(it["item_id"]),
            "dataset": str(it["dataset"]),
            "n_hops": int(it["n_hops"]),
            "pool_size": len(cand_strs),
            "sufficient": int(it["sufficient"]),
            "dropout_mode": str(it["dropout_mode"]),
            "p_sufficient": (
                round(float(pred["p_sufficient"]), 6) if pred.get("p_sufficient") is not None else None
            ),
        }
        if pred.get("suff_logit") is not None:
            rec["suff_logit"] = round(float(pred["suff_logit"]), 6)
        records.append(rec)

    summary = summarize_sufficiency_records(records)
    payload = {
        "arm": predictor.name,
        "evaluation": "controlled_k20_sufficiency",
        "seed": int(seed),
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def evaluate_regime_b_open_corpus(
    predictor: ControllerPredictor,
    bank_pkg: Dict[str, Any],
    first_stage_top50: Sequence[Sequence[int]],
    retriever_name: str,
    bm25: FastSparseBM25,
    dense_index: Optional[DenseBGEM3Index] = None,
    bge_encoder: Optional[Any] = None,
    save_path: Optional[Path] = None,
    slice_start: int = 500,
    slice_end: int = 1500,
    k_turn1: int = 20,
    k_turn2: int = 20,
    tau_sel: float = 0.5,
    tau_stop: float = 0.5,
    answerer_model: Any = None,
    answerer_tok: Any = None,
    answerer_model_id: str = "",
    answerer_device: Optional[torch.device] = None,
    answerer_batch_size: int = 16,
    log_every: int = 200,
) -> Dict[str, Any]:
    meta = get_2wiki_dev_slice(bank_pkg, start=slice_start, end=slice_end)
    assert_no_reserve_half2([str(m["item_id"]) for m in meta], context=f"regime_b:{predictor.name}:{retriever_name}")
    assert len(meta) == len(first_stage_top50), f"Length mismatch: {len(meta)} vs {len(first_stage_top50)}"

    bp: Sequence[str] = bank_pkg["bank_passages"]
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    t1_sel_passages: List[List[str]] = []
    t2_sel_passages: List[List[str]] = []

    for i, m in enumerate(meta):
        q = str(m["question"])
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        t1_pids = [int(x) for x in first_stage_top50[i][:k_turn1]]
        t1_texts = [bp[pid] for pid in t1_pids]

        pred1 = predictor.predict_pool(q, t1_texts, bm25=bm25)
        sc1 = [float(x) for x in pred1["scores"]]
        pr1 = [float(x) for x in pred1["probs"]] if pred1.get("probs") is not None else None
        if pred1.get("selected_dynamic") is not None and 2 <= len(pred1["selected_dynamic"]) <= 4:
            sel1_local = [int(x) for x in pred1["selected_dynamic"]]
        else:
            sel1_local = select_dynamic_indices(sc1, probs=pr1, tau_sel=tau_sel, min_k=2, max_k=4)
        sel1_pids = [t1_pids[j] for j in sel1_local]
        sel1_k4_pids = [t1_pids[j] for j in select_topk_indices(sc1, k=4)]
        p_suff = float(pred1["p_sufficient"]) if pred1.get("p_sufficient") is not None else None
        bridge_terms = list(pred1.get("bridge_terms") or [])
        has_turn2 = (p_suff is not None) or bool(bridge_terms)

        t1_ch = int(g1 in set(sel1_pids) and g2 in set(sel1_pids))
        t1_k4_ch = int(g1 in set(sel1_k4_pids) and g2 in set(sel1_k4_pids))
        pool1_ceil = int(g1 in set(t1_pids) and g2 in set(t1_pids))

        if not has_turn2:
            t2_pool_pids = list(t1_pids)
            sel2_pids = list(sel1_k4_pids)
            sel2_k4_pids = list(sel1_k4_pids)
            t2_ch = t1_k4_ch
            t2_k4_ch = t1_k4_ch
            pool2_ceil = pool1_ceil
            escalated = False
            final_pids = list(sel1_k4_pids)
            final_ch = t1_k4_ch
            t2_lat_ms = 0.0
        else:
            # Exclude only retained top-4 Turn-1 passages during Turn-2 retrieval so gold Hop-2
            # passages ranked 5..20 in Turn 1 remain eligible without duplicating keep_t1.
            keep_t1 = sel1_k4_pids[:4]
            keep_set = set(keep_t1)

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

            t2_pool_pids = list(keep_t1) + [d for d in t2_pids if d not in keep_set][: max(0, k_turn1 - len(keep_t1))]
            for d in t1_pids:
                if len(t2_pool_pids) >= k_turn1:
                    break
                if d not in set(t2_pool_pids):
                    t2_pool_pids.append(d)

            t2_pool_texts = [bp[pid] for pid in t2_pool_pids]
            pred2 = predictor.predict_pool(q, t2_pool_texts, bm25=bm25)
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
            t2_lat_ms = float(pred2["latency_ms"]) if pred2.get("latency_ms") is not None else None

        records.append(
            {
                "item_id": str(m["item_id"]),
                "gold_bank_pair": [g1, g2],
                "turn1_pool_ceiling": pool1_ceil,
                "turn2_pool_ceiling": pool2_ceil,
                "p_sufficient": (round(p_suff, 6) if p_suff is not None else None),
                "escalated_at_tau_stop": escalated,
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
                "turn2_latency_ms": (round(t2_lat_ms, 3) if t2_lat_ms is not None else None),
            }
        )
        t1_sel_passages.append([bp[pid] for pid in sel1_pids])
        t2_sel_passages.append([bp[pid] for pid in sel2_pids])

        if log_every > 0 and ((i + 1) % log_every == 0 or (i + 1) == len(meta)):
            print(
                f"  [Regime B | {predictor.name} | {retriever_name}] {i + 1}/{len(meta)} "
                f"T1={100.0 * np.mean([r['turn1_chain_hit'] for r in records]):.2f}% "
                f"T2={100.0 * np.mean([r['turn2_chain_hit'] for r in records]):.2f}% "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    if answerer_model is not None and answerer_tok is not None and answerer_device is not None:
        qs = [str(m["question"]) for m in meta]
        als = [list(m.get("aliases") or [m["answer"]]) for m in meta]
        ans1 = evaluate_answerer_on_selections(
            answerer_model, answerer_tok, answerer_model_id, qs, als, t1_sel_passages, answerer_device, answerer_batch_size
        )
        ans2 = evaluate_answerer_on_selections(
            answerer_model, answerer_tok, answerer_model_id, qs, als, t2_sel_passages, answerer_device, answerer_batch_size
        )
        for rec, a1, a2 in zip(records, ans1, ans2):
            rec["turn1_em_hit"] = a1["em_hit"]
            rec["turn1_f1"] = a1["f1"]
            rec["turn1_prompt_toks"] = a1["prompt_toks"]
            rec["turn1_pred_ans"] = a1["pred_ans"]
            rec["turn2_em_hit"] = a2["em_hit"]
            rec["turn2_f1"] = a2["f1"]
            rec["turn2_prompt_toks"] = a2["prompt_toks"]
            rec["turn2_pred_ans"] = a2["pred_ans"]
            esc = rec["escalated_at_tau_stop"]
            rec["final_em_hit"] = a2["em_hit"] if esc else a1["em_hit"]
            rec["final_prompt_toks"] = a2["prompt_toks"] if esc else a1["prompt_toks"]

    routing_summary = summarize_regime_b_routing_curve(records)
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
        "escalation_rate_pct": round(100.0 * float(np.mean([int(r["escalated_at_tau_stop"]) for r in records])), 3),
        "mean_selected_k": round(float(np.mean([len(r["final_selected_pids"]) for r in records])), 3),
        "routing_curve": routing_summary,
    }
    if records and "final_em_hit" in records[0]:
        summary["final_e2e_em_pct"] = round(100.0 * float(np.mean([r["final_em_hit"] for r in records])), 3)
        summary["mean_final_prompt_toks"] = round(float(np.mean([r["final_prompt_toks"] for r in records])), 1)
    t1_lats = [r["turn1_latency_ms"] for r in records if r.get("turn1_latency_ms") is not None]
    if t1_lats:
        summary["turn1_latency_ms"] = summarize_latency_ms(t1_lats)

    payload = {
        "arm": predictor.name,
        "regime": "B",
        "retriever": retriever_name,
        "slice": [slice_start, slice_end],
        "tau_sel": float(tau_sel),
        "tau_stop": float(tau_stop),
        "answerer_model_id": answerer_model_id or None,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def benchmark_solo_latency(
    fn_step: Callable[[Dict[str, Any]], Any],
    items: Sequence[Dict[str, Any]],
    warmup: int = 10,
    n_bench: int = 100,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    assert_pool_no_reserve_half2(items, context="latency_benchmark")
    n_avail = len(items)
    if n_avail == 0:
        return {"summary": summarize_latency_ms([]), "latencies_ms": []}

    for i in range(warmup):
        fn_step(items[i % n_avail])
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)

    lats: List[float] = []
    for i in range(n_bench):
        it = items[(warmup + i) % n_avail]
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        fn_step(it)
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        lats.append(round(1000.0 * (time.perf_counter() - t0), 3))

    return {
        "warmup": int(warmup),
        "n_bench": int(n_bench),
        "summary": summarize_latency_ms(lats),
        "latencies_ms": lats,
    }
