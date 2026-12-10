#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.bm25 import FastSparseBM25
from scry.data.code_locks import assert_pool_stage2_locks
from scry.data.locks import assert_pool_no_reserve_half2
from scry.data.open_corpus import (
    DenseBGEM3Index,
    format_turn2_dense_query,
    get_2wiki_dev_slice,
    get_data_cache_dir,
    load_2wiki_dev_open_corpus_bank,
    run_turn2_bm25_union,
)
from scry.data.pools import (
    build_controlled_sufficiency_eval_pool,
    get_hotpotqa_train_titles,
    load_2wiki_dev_500_1500,
    load_hotpotqa_val_500,
    load_musique_pools,
)
from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.baselines import BGEM3PoolPredictor
from scry.eval.harness import (
    evaluate_controlled_sufficiency,
    evaluate_order_invariance,
)
from scry.eval.metrics import (
    compute_chain_recall,
    compute_final_hop_hit,
    compute_fractional_gold_recall,
    select_topk_indices,
    summarize_latency_ms,
    summarize_regime_a_records,
    summarize_regime_b_routing_curve,
)
from scry.data.stage2_code import load_musique_dev_d50
from scry.models.decoded_sft import (
    DecodedSFTConfig,
    DecodedSFTPredictor,
    _is_offline_env,
)
from scry.train.decoded_sft_trainer import DecodedSFTTrainConfig, train_decoded_sft
from scry.train.schedule import load_stage1_training_schedule

EXPECTED_SEED42_SCHEDULE_PREFIX = "5e8b44537448"
DEFAULT_OUTPUT_DIR = "results/stage2/decoded_sft_0.8b_seed42"


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_p, p)


def _query_gpu_power_limits_watts() -> List[float]:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        out: List[float] = []
        for line in r.stdout.strip().splitlines():
            s = line.strip()
            if s:
                out.append(float(s))
        return out
    except Exception:
        return []


def _compute_passage_f1_and_exact_set(
    selected: Sequence[int],
    gold_indices: Sequence[int],
) -> Tuple[float, int]:
    s_set = {int(x) for x in selected}
    g_set = {int(x) for x in gold_indices}
    exact = int(s_set == g_set)
    if not s_set and not g_set:
        return 1.0, 1
    if not s_set or not g_set:
        return 0.0, 0
    inter = len(s_set & g_set)
    if inter == 0:
        return 0.0, 0
    prec = inter / float(len(s_set))
    rec = inter / float(len(g_set))
    return float(2.0 * prec * rec / (prec + rec)), exact


def _item_direction(gold_hop_order: Sequence[int]) -> Optional[str]:
    if len(gold_hop_order) < 2:
        return None
    h0, h_last = int(gold_hop_order[0]), int(gold_hop_order[-1])
    if h0 == h_last:
        return None
    return "bridge_before_answer" if h0 < h_last else "answer_before_bridge"


def _answerer_short_tag(model_id: str) -> str:
    low = model_id.lower()
    if "4b" in low:
        return "4b"
    if "9b" in low:
        return "9b"
    if "8b" in low:
        return "8b"
    return Path(model_id).name.lower().replace(".", "_")


def evaluate_decoded_sft_regime_a(
    predictor: DecodedSFTPredictor,
    items: Sequence[Dict[str, Any]],
    dataset_name: str,
    save_path: Path,
    log_every: int = 250,
) -> Dict[str, Any]:
    assert_pool_no_reserve_half2(items, context=f"decoded_sft_regime_a:{dataset_name}")
    assert_pool_stage2_locks(items, context=f"decoded_sft_regime_a:{dataset_name}")
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for idx, it in enumerate(items):
        cand_strs = [str(c["formatted"]) for c in it["candidates"]]
        pred = predictor.predict_pool(str(it["question"]), cand_strs)
        scores = [float(x) for x in pred["scores"]]
        gold_indices = [int(x) for x in it["gold_indices"]]
        gold_hop_order = [int(x) for x in (it.get("gold_hop_order") or [])]

        k_gold = max(1, len(gold_indices))
        sel_kg = select_topk_indices(scores, k=k_gold)
        sel_k4 = select_topk_indices(scores, k=4)
        sel_dyn = [int(x) for x in pred["selected_dynamic"]]
        dec_sel = [int(x) for x in pred["decoded_selected"]]

        f1_raw, em_set_raw = _compute_passage_f1_and_exact_set(dec_sel, gold_indices)
        f1_clamped, em_set_clamped = _compute_passage_f1_and_exact_set(sel_dyn, gold_indices)

        rec: Dict[str, Any] = {
            "item_id": str(it["item_id"]),
            "dataset": str(it["dataset"]),
            "n_hops": int(it["n_hops"]),
            "gold_indices": gold_indices,
            "gold_hop_order": gold_hop_order,
            "direction": _item_direction(gold_hop_order),
            "scores": [round(s, 5) for s in scores],
            "probs": None,
            "selected_k_gold": sel_kg,
            "selected_k4": sel_k4,
            "selected_dynamic": sel_dyn,
            "decoded_selected": dec_sel,
            "chain_hit_k_gold": int(compute_chain_recall(sel_kg, gold_indices)),
            "chain_hit_k4": int(compute_chain_recall(sel_k4, gold_indices)),
            "chain_hit_dynamic": int(compute_chain_recall(sel_dyn, gold_indices)),
            "chain_hit_decoded_raw": int(compute_chain_recall(dec_sel, gold_indices)),
            "fractional_gold_recall_k_gold": round(compute_fractional_gold_recall(sel_kg, gold_indices), 6),
            "fractional_gold_recall_k4": round(compute_fractional_gold_recall(sel_k4, gold_indices), 6),
            "fractional_gold_recall_dynamic": round(compute_fractional_gold_recall(sel_dyn, gold_indices), 6),
            "final_hop_hit_k_gold": compute_final_hop_hit(sel_kg, gold_hop_order),
            "final_hop_hit_k4": compute_final_hop_hit(sel_k4, gold_hop_order),
            "final_hop_hit_dynamic": compute_final_hop_hit(sel_dyn, gold_hop_order),
            "passage_f1_raw": round(f1_raw, 6),
            "exact_set_em_raw": int(em_set_raw),
            "passage_f1_clamped": round(f1_clamped, 6),
            "exact_set_em_clamped": int(em_set_clamped),
            "parse_valid": bool(pred["parse_valid"]),
            "decoded_sufficient": pred["decoded_sufficient"],
            "p_sufficient": round(float(pred["p_sufficient"]), 6),
            "p_sufficient_from_bpe": bool(pred["p_sufficient_from_bpe"]),
            "bridge_terms": pred["bridge_terms"],
            "decoded_text": str(pred["decoded_text"]),
            "gen_tokens": int(pred["gen_tokens"]),
            "decoded_tokens": int(pred["decoded_tokens"]),
            "latency_ms": round(float(pred["latency_ms"]), 3),
        }
        if "title_disjoint_hotpot" in (it.get("meta") or {}):
            rec["title_disjoint_hotpot"] = bool(it["meta"]["title_disjoint_hotpot"])
        records.append(rec)

        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(items)):
            print(
                f"  [Decoded-SFT Reg-A | {dataset_name}] {idx + 1}/{len(items)} "
                f"k_gold={100.0 * np.mean([r['chain_hit_k_gold'] for r in records]):.2f}% "
                f"dyn={100.0 * np.mean([r['chain_hit_dynamic'] for r in records]):.2f}% "
                f"parse={100.0 * np.mean([int(r['parse_valid']) for r in records]):.1f}% "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    summary = summarize_regime_a_records(records)
    if records:
        summary["parse_valid_pct"] = round(100.0 * float(np.mean([int(r["parse_valid"]) for r in records])), 3)
        summary["mean_gen_tokens"] = round(float(np.mean([int(r["gen_tokens"]) for r in records])), 2)
        summary["mean_decoded_k_raw"] = round(float(np.mean([len(r["decoded_selected"]) for r in records])), 3)
        summary["chain_recall_decoded_raw_pct"] = round(
            100.0 * float(np.mean([int(r["chain_hit_decoded_raw"]) for r in records])), 3
        )
        summary["passage_f1_raw_pct"] = round(
            100.0 * float(np.mean([float(r["passage_f1_raw"]) for r in records])), 3
        )
        summary["exact_set_em_raw_pct"] = round(
            100.0 * float(np.mean([int(r["exact_set_em_raw"]) for r in records])), 3
        )
        summary["passage_f1_clamped_pct"] = round(
            100.0 * float(np.mean([float(r["passage_f1_clamped"]) for r in records])), 3
        )
        summary["exact_set_em_clamped_pct"] = round(
            100.0 * float(np.mean([int(r["exact_set_em_clamped"]) for r in records])), 3
        )

    payload = {
        "arm": predictor.name,
        "regime": "A",
        "dataset": dataset_name,
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def _load_first_stage_top50_dev(
    retriever_name: str,
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    limit: Optional[int] = None,
) -> List[List[int]]:
    oc_dir = get_data_cache_dir("open_corpus")
    fs_path = oc_dir / f"2wiki_500_1500_{retriever_name}_top50.json"
    if fs_path.exists():
        fs_rec = json.loads(fs_path.read_text(encoding="utf-8"))
        top50 = [list(map(int, row)) for row in fs_rec["top50_ids"]]
        return top50[:limit] if limit is not None else top50
    if retriever_name == "bm25":
        meta = get_2wiki_dev_slice(bank_pkg, start=500, end=1500)
        if limit is not None:
            meta = meta[:limit]
        return [bm25.search_text_topk(str(m["question"]), k=50) for m in meta]
    raise FileNotFoundError(f"Missing cached Stage-0 first-stage top50: {fs_path}")


def evaluate_decoded_sft_regime_b(
    predictor: DecodedSFTPredictor,
    retriever_name: str,
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    save_path: Path,
    dense_index: Optional[DenseBGEM3Index] = None,
    bge_encoder: Optional[BGEM3PoolPredictor] = None,
    max_items: Optional[int] = None,
    k_turn1: int = 20,
    k_turn2: int = 20,
    log_every: int = 200,
) -> Dict[str, Any]:
    meta_slice = get_2wiki_dev_slice(bank_pkg, start=500, end=1500)
    if max_items is not None:
        meta_slice = meta_slice[: int(max_items)]
    assert_pool_no_reserve_half2(meta_slice, context=f"decoded_sft_regime_b_{retriever_name}")
    assert_pool_stage2_locks(meta_slice, context=f"decoded_sft_regime_b_{retriever_name}")

    top50_list = _load_first_stage_top50_dev(
        retriever_name, bank_pkg, bm25, limit=len(meta_slice)
    )
    bp: List[str] = bank_pkg["bank_passages"]
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for idx, (m, top50) in enumerate(zip(meta_slice, top50_list)):
        q = str(m["question"])
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        t1_pids = [int(x) for x in top50[:k_turn1]]
        t1_texts = [bp[pid] for pid in t1_pids]

        pred1 = predictor.predict_pool(q, t1_texts, bm25=bm25)
        sc1 = [float(x) for x in pred1["scores"]]
        sel1_dyn_local = [int(x) for x in pred1["selected_dynamic"]]
        sel1_k4_local = select_topk_indices(sc1, k=4)
        sel1_dyn_pids = [t1_pids[j] for j in sel1_dyn_local]
        sel1_k4_pids = [t1_pids[j] for j in sel1_k4_local]

        t1_ch = int(g1 in set(sel1_dyn_pids) and g2 in set(sel1_dyn_pids))
        t1_k4_ch = int(g1 in set(sel1_k4_pids) and g2 in set(sel1_k4_pids))
        pool1_ceil = int(g1 in set(t1_pids) and g2 in set(t1_pids))

        keep_t1 = sel1_k4_pids[:4]
        keep_set = set(keep_t1)
        bridge_terms = list(pred1.get("bridge_terms") or [])

        t_ret0 = time.perf_counter()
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
        t2_ret_ms = 1000.0 * (time.perf_counter() - t_ret0)

        t2_pool_pids = list(keep_t1) + [
            d for d in t2_pids if d not in keep_set
        ][: max(0, k_turn1 - len(keep_t1))]
        seen_union = set(t2_pool_pids)
        for d in t1_pids:
            if len(t2_pool_pids) >= k_turn1:
                break
            if d not in seen_union:
                t2_pool_pids.append(d)
                seen_union.add(d)

        t2_texts = [bp[pid] for pid in t2_pool_pids]
        pred2 = predictor.predict_pool(q, t2_texts, bm25=bm25)
        sc2 = [float(x) for x in pred2["scores"]]
        sel2_dyn_local = [int(x) for x in pred2["selected_dynamic"]]
        sel2_k4_local = select_topk_indices(sc2, k=4)
        sel2_dyn_pids = [t2_pool_pids[j] for j in sel2_dyn_local]
        sel2_k4_pids = [t2_pool_pids[j] for j in sel2_k4_local]

        t2_ch = int(g1 in set(sel2_dyn_pids) and g2 in set(sel2_dyn_pids))
        t2_k4_ch = int(g1 in set(sel2_k4_pids) and g2 in set(sel2_k4_pids))
        pool2_ceil = int(g1 in set(t2_pool_pids) and g2 in set(t2_pool_pids))

        dec_suff_t1 = pred1["decoded_sufficient"]
        esc_binary = bool(dec_suff_t1 != 1)
        final_bin_pids = sel2_dyn_pids if esc_binary else sel1_dyn_pids
        final_bin_ch = t2_ch if esc_binary else t1_ch

        records.append(
            {
                "item_id": str(m["item_id"]),
                "question": q,
                "answer": str(m["answer"]),
                "aliases": list(m["aliases"]),
                "gold_bank_pair": [g1, g2],
                "turn1_pool_pids": t1_pids,
                "turn1_pool_ceiling_hit": pool1_ceil,
                "turn1_selected_pids": sel1_dyn_pids,
                "turn1_k4_pids": sel1_k4_pids,
                "turn1_chain_hit": t1_ch,
                "turn1_k4_chain_hit": t1_k4_ch,
                "turn1_decoded_selected": [int(x) for x in pred1["decoded_selected"]],
                "turn1_decoded_sufficient": dec_suff_t1,
                "p_sufficient": round(float(pred1["p_sufficient"]), 6),
                "turn1_parse_valid": bool(pred1["parse_valid"]),
                "turn1_gen_tokens": int(pred1["gen_tokens"]),
                "turn1_decoded_text": str(pred1["decoded_text"]),
                "turn1_bridge_terms": bridge_terms,
                "turn1_latency_ms": round(float(pred1["latency_ms"]), 3),
                "turn2_retrieval_ms": round(float(t2_ret_ms), 3),
                "turn2_pool_pids": t2_pool_pids,
                "turn2_pool_ceiling_hit": pool2_ceil,
                "turn2_selected_pids": sel2_dyn_pids,
                "turn2_k4_pids": sel2_k4_pids,
                "turn2_chain_hit": t2_ch,
                "turn2_k4_chain_hit": t2_k4_ch,
                "turn2_decoded_selected": [int(x) for x in pred2["decoded_selected"]],
                "turn2_parse_valid": bool(pred2["parse_valid"]),
                "turn2_gen_tokens": int(pred2["gen_tokens"]),
                "turn2_decoded_text": str(pred2["decoded_text"]),
                "turn2_latency_ms": round(float(pred2["latency_ms"]), 3),
                "escalated_binary_stop": esc_binary,
                "escalated_at_tau_stop": esc_binary,
                "final_selected_pids": final_bin_pids,
                "final_chain_hit": final_bin_ch,
            }
        )

        if log_every > 0 and ((idx + 1) % log_every == 0 or (idx + 1) == len(meta_slice)):
            print(
                f"  [Decoded-SFT Reg-B {retriever_name}] {idx + 1}/{len(meta_slice)} "
                f"t1={100.0 * np.mean([r['turn1_chain_hit'] for r in records]):.2f}% "
                f"always={100.0 * np.mean([r['turn2_chain_hit'] for r in records]):.2f}% "
                f"bin_stop={100.0 * np.mean([r['final_chain_hit'] for r in records]):.2f}% "
                f"esc={100.0 * np.mean([int(r['escalated_binary_stop']) for r in records]):.1f}% "
                f"({time.time() - t0:.1f}s)",
                flush=True,
            )

    routing_summary = summarize_regime_b_routing_curve(records)
    n_rec = max(1, len(records))
    summary: Dict[str, Any] = {
        "n": len(records),
        "retriever": retriever_name,
        "turn1_pool_ceiling_pct": round(100.0 * float(np.mean([r["turn1_pool_ceiling_hit"] for r in records])), 3) if records else 0.0,
        "turn2_pool_ceiling_pct": round(100.0 * float(np.mean([r["turn2_pool_ceiling_hit"] for r in records])), 3) if records else 0.0,
        "turn1_chain_pct": round(100.0 * float(np.mean([r["turn1_chain_hit"] for r in records])), 3) if records else 0.0,
        "turn1_k4_chain_pct": round(100.0 * float(np.mean([r["turn1_k4_chain_hit"] for r in records])), 3) if records else 0.0,
        "turn2_always_escalate_chain_pct": round(100.0 * float(np.mean([r["turn2_chain_hit"] for r in records])), 3) if records else 0.0,
        "turn2_k4_chain_pct": round(100.0 * float(np.mean([r["turn2_k4_chain_hit"] for r in records])), 3) if records else 0.0,
        "binary_stop_gate_chain_pct": round(100.0 * float(np.mean([r["final_chain_hit"] for r in records])), 3) if records else 0.0,
        "binary_stop_gate_escalation_rate_pct": round(100.0 * float(np.mean([int(r["escalated_binary_stop"]) for r in records])), 3) if records else 0.0,
        "turn1_parse_valid_pct": round(100.0 * float(np.mean([int(r["turn1_parse_valid"]) for r in records])), 3) if records else 0.0,
        "turn2_parse_valid_pct": round(100.0 * float(np.mean([int(r["turn2_parse_valid"]) for r in records])), 3) if records else 0.0,
        "mean_turn1_gen_tokens": round(sum(r["turn1_gen_tokens"] for r in records) / n_rec, 2) if records else 0.0,
        "mean_turn2_gen_tokens": round(sum(r["turn2_gen_tokens"] for r in records) / n_rec, 2) if records else 0.0,
        "mean_turn2_retrieval_ms": round(sum(r["turn2_retrieval_ms"] for r in records) / n_rec, 3) if records else 0.0,
        "turn1_latency_ms": summarize_latency_ms([r["turn1_latency_ms"] for r in records]),
        "turn2_latency_ms": summarize_latency_ms([r["turn2_latency_ms"] for r in records]),
        "routing_curve": routing_summary,
    }

    payload = {
        "arm": predictor.name,
        "regime": "B",
        "retriever": retriever_name,
        "slice": [500, 500 + len(records)],
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    _write_json(save_path, payload)
    return payload


def _score_answerers_on_dev_outputs(
    answerer_models: Sequence[str],
    regime_a_payloads: Dict[str, Dict[str, Any]],
    regime_a_pools: Dict[str, List[Dict[str, Any]]],
    regime_b_payloads: Dict[str, Dict[str, Any]],
    bank_pkg: Optional[Dict[str, Any]],
    eval_dir: Path,
    device: torch.device,
    batch_size: int = 16,
    arm_name: str = "decoded_sft_0_8b_seed42",
) -> Dict[str, Any]:
    ans_summary: Dict[str, Any] = {}
    bp: Optional[List[str]] = bank_pkg["bank_passages"] if bank_pkg is not None else None

    for ans_id in answerer_models:
        tag = _answerer_short_tag(ans_id)
        ans_model, ans_tok = load_frozen_answerer(ans_id, device=device, dtype=torch.bfloat16)
        per_model: Dict[str, Any] = {"model_id": ans_id, "regime_a": {}, "regime_b": {}}

        for ds_name, payload in regime_a_payloads.items():
            items = regime_a_pools[ds_name]
            recs = payload["items"]
            questions = [str(it["question"]) for it in items]
            aliases_list = [
                list(it.get("aliases") or ([it["answer"]] if it.get("answer") else []))
                for it in items
            ]
            sel_passages = [
                [str(it["candidates"][int(i)]["formatted"]) for i in r["selected_dynamic"]]
                for it, r in zip(items, recs)
            ]
            rows = evaluate_answerer_on_selections(
                model=ans_model,
                tok=ans_tok,
                model_id=ans_id,
                questions=questions,
                aliases_list=aliases_list,
                selected_passages_list=sel_passages,
                device=device,
                batch_size=batch_size,
            )
            out_items = [
                {"item_id": str(it["item_id"]), "selected_dynamic": r["selected_dynamic"], **ar}
                for it, r, ar in zip(items, recs, rows)
            ]
            n_it = max(1, len(out_items))
            ds_sum = {
                "n": len(out_items),
                "em_pct": round(100.0 * sum(int(x["em_hit"]) for x in out_items) / n_it, 3),
                "f1_pct": round(100.0 * sum(float(x["f1"]) for x in out_items) / n_it, 3),
                "mean_prompt_toks": round(sum(int(x["prompt_toks"]) for x in out_items) / n_it, 1),
                "mean_answerer_ms": round(sum(float(x["answerer_ms"]) for x in out_items) / n_it, 3),
            }
            _write_json(
                eval_dir / f"ans_{tag}_{ds_name}_{arm_name}_dynamic.json",
                {
                    "arm": arm_name,
                    "dataset": ds_name,
                    "answerer_model_id": ans_id,
                    "summary": ds_sum,
                    "items": out_items,
                },
            )
            per_model["regime_a"][ds_name] = ds_sum

        if bp is not None:
            for ret_name, payload in regime_b_payloads.items():
                recs = payload["items"]
                questions = [str(r["question"]) for r in recs]
                aliases_list = [list(r["aliases"]) for r in recs]

                t1_pass = [[bp[int(pid)] for pid in r["turn1_selected_pids"]] for r in recs]
                t2_pass = [[bp[int(pid)] for pid in r["turn2_selected_pids"]] for r in recs]

                rows_t1 = evaluate_answerer_on_selections(
                    model=ans_model,
                    tok=ans_tok,
                    model_id=ans_id,
                    questions=questions,
                    aliases_list=aliases_list,
                    selected_passages_list=t1_pass,
                    device=device,
                    batch_size=batch_size,
                )
                rows_t2 = evaluate_answerer_on_selections(
                    model=ans_model,
                    tok=ans_tok,
                    model_id=ans_id,
                    questions=questions,
                    aliases_list=aliases_list,
                    selected_passages_list=t2_pass,
                    device=device,
                    batch_size=batch_size,
                )

                combined_items: List[Dict[str, Any]] = []
                for r, r1, r2 in zip(recs, rows_t1, rows_t2):
                    esc = bool(r["escalated_binary_stop"])
                    fin = r2 if esc else r1
                    combined_items.append(
                        {
                            "item_id": str(r["item_id"]),
                            "p_sufficient": r["p_sufficient"],
                            "turn1_chain_hit": r["turn1_chain_hit"],
                            "turn2_chain_hit": r["turn2_chain_hit"],
                            "escalated_binary_stop": esc,
                            "final_chain_hit": r["final_chain_hit"],
                            "turn1_em_hit": int(r1["em_hit"]),
                            "turn1_f1": float(r1["f1"]),
                            "turn1_pred_ans": r1["pred_ans"],
                            "turn1_prompt_toks": int(r1["prompt_toks"]),
                            "turn1_answerer_ms": float(r1["answerer_ms"]),
                            "turn2_em_hit": int(r2["em_hit"]),
                            "turn2_f1": float(r2["f1"]),
                            "turn2_pred_ans": r2["pred_ans"],
                            "turn2_prompt_toks": int(r2["prompt_toks"]),
                            "turn2_answerer_ms": float(r2["answerer_ms"]),
                            "binary_stop_em_hit": int(fin["em_hit"]),
                            "binary_stop_f1": float(fin["f1"]),
                            "binary_stop_pred_ans": fin["pred_ans"],
                            "binary_stop_prompt_toks": int(fin["prompt_toks"]),
                            "binary_stop_answerer_ms": float(fin["answerer_ms"]),
                        }
                    )

                n_r = max(1, len(combined_items))
                routing_with_em = summarize_regime_b_routing_curve(combined_items)
                rb_sum = {
                    "n": len(combined_items),
                    "turn1_em_pct": round(100.0 * sum(x["turn1_em_hit"] for x in combined_items) / n_r, 3),
                    "turn1_f1_pct": round(100.0 * sum(x["turn1_f1"] for x in combined_items) / n_r, 3),
                    "always_escalate_em_pct": round(100.0 * sum(x["turn2_em_hit"] for x in combined_items) / n_r, 3),
                    "always_escalate_f1_pct": round(100.0 * sum(x["turn2_f1"] for x in combined_items) / n_r, 3),
                    "binary_stop_gate_em_pct": round(100.0 * sum(x["binary_stop_em_hit"] for x in combined_items) / n_r, 3),
                    "binary_stop_gate_f1_pct": round(100.0 * sum(x["binary_stop_f1"] for x in combined_items) / n_r, 3),
                    "binary_stop_gate_escalation_rate_pct": round(
                        100.0 * sum(int(x["escalated_binary_stop"]) for x in combined_items) / n_r, 3
                    ),
                    "mean_always_escalate_prompt_toks": round(
                        sum(x["turn2_prompt_toks"] for x in combined_items) / n_r, 1
                    ),
                    "mean_binary_stop_prompt_toks": round(
                        sum(x["binary_stop_prompt_toks"] for x in combined_items) / n_r, 1
                    ),
                    "routing_curve_with_em": routing_with_em,
                }
                _write_json(
                    eval_dir / f"ans_{tag}_regime_b_{ret_name}_{arm_name}.json",
                    {
                        "arm": arm_name,
                        "regime": "B",
                        "retriever": ret_name,
                        "answerer_model_id": ans_id,
                        "summary": rb_sum,
                        "items": combined_items,
                    },
                )
                per_model["regime_b"][ret_name] = rb_sum

        ans_summary[tag] = per_model
        del ans_model, ans_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return ans_summary


def run_solo_latency_benchmark(
    ckpt_dir: Path,
    out_path: Path,
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    warmup: int = 10,
    n_bench: int = 100,
) -> Dict[str, Any]:
    msq_d20 = load_musique_pools(split="validation", seed=42, target_k=20)
    msq_d50 = load_musique_dev_d50(seed=42)
    assert_pool_no_reserve_half2(msq_d20, context="decoded_sft_lat_d20")
    assert_pool_no_reserve_half2(msq_d50, context="decoded_sft_lat_d50")

    need = int(warmup) + int(n_bench)
    d20_slice = list(msq_d20[:need])
    d50_slice = list(msq_d50[:need])
    power_limits = _query_gpu_power_limits_watts()

    results: Dict[str, Any] = {
        "checkpoint_dir": str(ckpt_dir),
        "warmup": int(warmup),
        "n_bench": int(n_bench),
        "power_limit_watts": power_limits[0] if power_limits else None,
        "all_gpu_power_limits_watts": power_limits,
        "arms": {},
    }

    for compile_flag, mode_tag in [(False, "eager"), (True, "compiled")]:
        pred = DecodedSFTPredictor.from_checkpoint(
            ckpt_dir,
            device=device,
            dtype=dtype,
            compile_decode=compile_flag,
            name=f"decoded_sft_0_8b_{mode_tag}",
        )
        for pool_tag, pool_items in [("musique_d20", d20_slice), ("musique_d50", d50_slice)]:
            for it in pool_items[: int(warmup)]:
                cands = [str(c["formatted"]) for c in it["candidates"]]
                pred.predict_pool(str(it["question"]), cands)

            lats: List[float] = []
            gen_toks: List[int] = []
            parse_ok: List[int] = []
            for it in pool_items[int(warmup) : int(warmup) + int(n_bench)]:
                cands = [str(c["formatted"]) for c in it["candidates"]]
                res = pred.predict_pool(str(it["question"]), cands)
                lats.append(round(float(res["latency_ms"]), 3))
                gen_toks.append(int(res["gen_tokens"]))
                parse_ok.append(int(bool(res["parse_valid"])))

            arm_key = f"{pool_tag}_{mode_tag}"
            results["arms"][arm_key] = {
                "dataset": pool_tag,
                "mode": mode_tag,
                "batch_size": 1,
                "summary": summarize_latency_ms(lats),
                "mean_gen_tokens": round(float(np.mean(gen_toks)), 2) if gen_toks else 0.0,
                "med_gen_tokens": round(float(np.median(gen_toks)), 2) if gen_toks else 0.0,
                "parse_valid_pct": round(100.0 * float(np.mean(parse_ok)), 2) if parse_ok else 0.0,
                "latencies_ms": lats,
                "gen_tokens": gen_toks,
            }
            print(
                f"  [Latency {arm_key}] med={results['arms'][arm_key]['summary']['med_ms']:.2f} ms "
                f"p90={results['arms'][arm_key]['summary']['p90_ms']:.2f} ms "
                f"mean_toks={results['arms'][arm_key]['mean_gen_tokens']:.1f}",
                flush=True,
            )

        del pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_json(out_path, results)
    return results


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Train, dev-evaluate, and 600W solo-latency-benchmark matched Decoded-SFT-0.8B control."
    )
    p.add_argument("--train", action="store_true", help="Train Decoded-SFT-0.8B on exact Stage-1 Seed-42 schedule.")
    p.add_argument("--eval-dev", action="store_true", help="Run full dev evaluation (Regime A, Sufficiency, Order-Inv, Regime B + 4B/9B EM).")
    p.add_argument("--bench-latency", action="store_true", help="Run 600W 100%%-idle solo bs=1 latency on d=20 & d=50 (eager & compiled).")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR)
    p.add_argument("--checkpoint-dir", type=str, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-cand-tokens", type=int, default=256)
    p.add_argument("--max-query-tokens", type=int, default=128)
    p.add_argument("--max-new-tokens", type=int, default=48)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--order-n", type=int, default=300)
    p.add_argument(
        "--eval-answerer-models",
        nargs="+",
        default=["Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B"],
    )
    p.add_argument("--answerer-batch-size", type=int, default=16)
    p.add_argument("--skip-answerers", action="store_true")
    p.add_argument("--skip-regime-a", action="store_true")
    p.add_argument("--skip-order-invariance", action="store_true")
    p.add_argument("--skip-sufficiency", action="store_true")
    p.add_argument("--skip-regime-b-bm25", action="store_true")
    p.add_argument("--skip-regime-b-bge", action="store_true")
    p.add_argument("--dense-index-path", type=str, default=None)
    p.add_argument("--latency-warmup", type=int, default=10)
    p.add_argument("--latency-n-bench", type=int, default=100)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not (args.train or args.eval_dev or args.bench_latency):
        raise ValueError("Specify at least one of --train, --eval-dev, or --bench-latency.")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir / "final")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    dev = torch.device(args.device)

    if args.train:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        train_items = load_stage1_training_schedule(
            seed=args.seed, mix_hotpot_20k=False, expected_k=20
        )
        assert_pool_no_reserve_half2(train_items, context="decoded_sft_train_schedule")
        assert_pool_stage2_locks(train_items, context="decoded_sft_train_schedule")
        if int(args.seed) == 42:
            if len(train_items) != 23938:
                raise ValueError(f"Expected 23,938 Stage-1 train items for seed=42, got {len(train_items)}")

        offline = _is_offline_env()
        tok = AutoTokenizer.from_pretrained(
            args.model_id, trust_remote_code=True, local_files_only=offline
        )
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        lm = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            dtype=dtype,
            attn_implementation=args.attn_implementation,
            trust_remote_code=True,
            local_files_only=offline,
        ).to(dev)

        model_cfg = DecodedSFTConfig(
            model_id=args.model_id,
            max_cand_tokens=args.max_cand_tokens,
            max_query_tokens=args.max_query_tokens,
            max_new_tokens=args.max_new_tokens,
            attn_implementation=args.attn_implementation,
        )
        train_cfg = DecodedSFTTrainConfig(
            seed=args.seed,
            epochs=args.epochs,
            micro_batch_size=args.micro_batch_size,
            grad_accum_steps=args.grad_accum_steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            min_lr_ratio=args.min_lr_ratio,
            max_grad_norm=args.max_grad_norm,
            max_cand_tokens=args.max_cand_tokens,
            max_query_tokens=args.max_query_tokens,
            max_new_tokens=args.max_new_tokens,
            expected_k=20,
            log_every=args.log_every,
            save_every=args.save_every,
            max_steps=args.max_steps,
        )
        exp_sha_prefix = EXPECTED_SEED42_SCHEDULE_PREFIX if int(args.seed) == 42 else None
        train_sum = train_decoded_sft(
            model=lm,
            tokenizer=tok,
            train_items=train_items,
            output_dir=out_dir,
            cfg=train_cfg,
            model_cfg=model_cfg,
            expected_schedule_sha_prefix=exp_sha_prefix,
            extra_meta={"mix_hotpot_20k": False, "zero_2wiki_training": True},
        )
        print(json.dumps(train_sum, indent=2), flush=True)
        ckpt_dir = Path(train_sum["checkpoint_dir"])
        del lm, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.eval_dev:
        eval_dir = out_dir / "eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        arm_name = f"decoded_sft_0_8b_seed{args.seed}"

        summary_path = eval_dir / "decoded_sft_eval_summary.json"
        if summary_path.is_file():
            eval_summary: Dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            eval_summary = {
                "arm": arm_name,
                "checkpoint_dir": str(ckpt_dir),
                "seed": int(args.seed),
            }

        predictor = DecodedSFTPredictor.from_checkpoint(
            ckpt_dir, device=dev, dtype=dtype, compile_decode=False, name=arm_name
        )

        msq_dev = load_musique_pools(split="validation", seed=42, target_k=20)
        hp_titles = get_hotpotqa_train_titles(seed=42, n_items=20000)
        twiki_dev = load_2wiki_dev_500_1500(seed=42, target_k=20, hotpot_train_titles=hp_titles)
        hp_val = load_hotpotqa_val_500(seed=42, target_k=20)
        if args.max_items is not None:
            msq_dev = msq_dev[: args.max_items]
            twiki_dev = twiki_dev[: args.max_items]
            hp_val = hp_val[: args.max_items]

        regime_a_payloads: Dict[str, Dict[str, Any]] = {}
        regime_a_pools: Dict[str, List[Dict[str, Any]]] = {}
        if not args.skip_regime_a:
            for ds_name, ds_items in [
                ("musique_dev", msq_dev),
                ("hotpotqa_val", hp_val),
                ("2wiki_dev", twiki_dev),
            ]:
                res = evaluate_decoded_sft_regime_a(
                    predictor=predictor,
                    items=ds_items,
                    dataset_name=ds_name,
                    save_path=eval_dir / f"{ds_name}_{arm_name}.json",
                )
                regime_a_payloads[ds_name] = res
                regime_a_pools[ds_name] = list(ds_items)
                eval_summary[f"regime_a_{ds_name}"] = res["summary"]
                _write_json(summary_path, eval_summary)

        if not args.skip_sufficiency:
            for ds_name, ds_items in [("musique_dev", msq_dev), ("2wiki_dev", twiki_dev)]:
                suff_pool = build_controlled_sufficiency_eval_pool(ds_items, seed=12345, target_k=20)
                sres = evaluate_controlled_sufficiency(
                    predictor=predictor,
                    items=suff_pool,
                    save_path=eval_dir / f"sufficiency_{ds_name}_{arm_name}.json",
                    seed=12345,
                    already_controlled=True,
                )
                eval_summary[f"sufficiency_{ds_name}"] = sres["summary"]
                _write_json(summary_path, eval_summary)

        if not args.skip_order_invariance:
            for ds_name, ds_items in [("musique_dev", msq_dev), ("2wiki_dev", twiki_dev)]:
                ores = evaluate_order_invariance(
                    predictor=predictor,
                    items=ds_items[: args.order_n],
                    save_path=eval_dir / f"order_invariance_{ds_name}_{arm_name}.json",
                    seeds=(101, 202, 303),
                )
                eval_summary[f"order_invariance_{ds_name}"] = ores["summary"]
                _write_json(summary_path, eval_summary)

        regime_b_payloads: Dict[str, Dict[str, Any]] = {}
        bank_pkg: Optional[Dict[str, Any]] = None
        if not (args.skip_regime_b_bm25 and args.skip_regime_b_bge):
            bank_pkg = load_2wiki_dev_open_corpus_bank()
            bm25_idx = FastSparseBM25(bank_pkg["bank_passages"], verbose=False)

            if not args.skip_regime_b_bm25:
                rb_bm25 = evaluate_decoded_sft_regime_b(
                    predictor=predictor,
                    retriever_name="bm25",
                    bank_pkg=bank_pkg,
                    bm25=bm25_idx,
                    save_path=eval_dir / f"regime_b_bm25_{arm_name}.json",
                    max_items=args.max_items,
                )
                regime_b_payloads["bm25"] = rb_bm25
                eval_summary["regime_b_bm25"] = rb_bm25["summary"]
                _write_json(summary_path, eval_summary)

            if not args.skip_regime_b_bge:
                oc_dir = get_data_cache_dir("open_corpus")
                default_bge = oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy"
                bge_path = Path(args.dense_index_path) if args.dense_index_path else default_bge
                if bge_path.is_file():
                    dense_idx = DenseBGEM3Index(bge_path, device=str(dev))
                    bge_enc = BGEM3PoolPredictor(device=str(dev))
                    rb_bge = evaluate_decoded_sft_regime_b(
                        predictor=predictor,
                        retriever_name="bge_m3",
                        bank_pkg=bank_pkg,
                        bm25=bm25_idx,
                        dense_index=dense_idx,
                        bge_encoder=bge_enc,
                        save_path=eval_dir / f"regime_b_bge_m3_{arm_name}.json",
                        max_items=args.max_items,
                    )
                    regime_b_payloads["bge_m3"] = rb_bge
                    eval_summary["regime_b_bge_m3"] = rb_bge["summary"]
                    _write_json(summary_path, eval_summary)
                    del dense_idx, bge_enc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (not args.skip_answerers) and args.eval_answerer_models and (regime_a_payloads or regime_b_payloads):
            ans_sum = _score_answerers_on_dev_outputs(
                answerer_models=args.eval_answerer_models,
                regime_a_payloads=regime_a_payloads,
                regime_a_pools=regime_a_pools,
                regime_b_payloads=regime_b_payloads,
                bank_pkg=bank_pkg,
                eval_dir=eval_dir,
                device=dev,
                batch_size=args.answerer_batch_size,
                arm_name=arm_name,
            )
            eval_summary["answerers"] = ans_sum
            _write_json(summary_path, eval_summary)

        print(json.dumps(eval_summary, indent=2), flush=True)

    if args.bench_latency:
        lat_out = run_solo_latency_benchmark(
            ckpt_dir=ckpt_dir,
            out_path=out_dir / "latency_decoded_sft.json",
            device=str(dev),
            dtype=dtype,
            warmup=args.latency_warmup,
            n_bench=args.latency_n_bench,
        )
        print(
            json.dumps(
                {
                    "power_limit_watts": lat_out["power_limit_watts"],
                    "arms": {
                        k: {kk: vv for kk, vv in v.items() if kk not in ("latencies_ms", "gen_tokens")}
                        for k, v in lat_out["arms"].items()
                    },
                },
                indent=2,
            ),
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
