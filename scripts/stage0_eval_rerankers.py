#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.adasparse import ADA_CFG, terms_from_kept
from scry.data.bm25 import FastSparseBM25, search_bm25_topL_scores
from scry.data.locks import assert_no_reserve_half2
from scry.data.open_corpus import (
    DenseBGEM3Index,
    format_turn2_dense_query,
    get_2wiki_dev_slice,
    get_data_cache_dir,
    load_2wiki_dev_open_corpus_bank,
)
from scry.data.pools import (
    get_hotpotqa_train_titles,
    load_2wiki_dev_500_1500,
    load_hotpotqa_val_500,
    load_musique_pools,
)
from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.baselines import (
    BGEM3PoolPredictor,
    BGERerankerV2M3Predictor,
    BM25PoolPredictor,
    DecodedListwisePredictor,
    Frozen4BPrefillPredictor,
    JinaRerankerV3Predictor,
)
from scry.eval.harness import (
    evaluate_order_invariance,
    evaluate_regime_a,
    evaluate_regime_b_open_corpus,
)
from scry.eval.metrics import select_topk_indices, summarize_latency_ms

ALL_ARMS = [
    "bm25",
    "bge_m3",
    "bge_reranker_v2_m3",
    "jina_reranker_v3",
    "frozen_4b_b2",
    "converged_4b_g2b",
    "frozen_4b_wave3_adasparse",
    "decoded_listwise_0.8b",
    "decoded_listwise_4b",
]

ALL_DATASETS = [
    "musique_dev",
    "hotpotqa_val",
    "2wiki_dev",
    "regime_b_bm25",
    "regime_b_bge_m3",
]


def _load_regime_a_dataset(name: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if name == "musique_dev":
        items = load_musique_pools(split="validation", seed=42, target_k=20)
    elif name == "hotpotqa_val":
        items = load_hotpotqa_val_500(seed=42, target_k=20)
    elif name == "2wiki_dev":
        hp_titles = get_hotpotqa_train_titles(seed=42, n_items=20000)
        items = load_2wiki_dev_500_1500(seed=42, target_k=20, hotpot_train_titles=hp_titles)
    else:
        raise ValueError(f"Unknown Regime A dataset: {name}")
    return items[:limit] if limit else items


def _build_predictor(arm: str, device: str, compiled: bool = False) -> Any:
    if arm == "bm25":
        return BM25PoolPredictor()
    if arm == "bge_m3":
        return BGEM3PoolPredictor(device=device)
    if arm == "bge_reranker_v2_m3":
        return BGERerankerV2M3Predictor(device=device, batch_size=20, compile_model=compiled)
    if arm == "jina_reranker_v3":
        return JinaRerankerV3Predictor(device=device, compile_model=compiled)
    if arm == "frozen_4b_b2":
        return Frozen4BPrefillPredictor(device=device, mode="frozen_b2")
    if arm == "converged_4b_g2b":
        return Frozen4BPrefillPredictor(device=device, mode="g2b_qk_lora")
    if arm == "decoded_listwise_0.8b":
        return DecodedListwisePredictor(model_id="Qwen/Qwen3.5-0.8B", device=device, compile_decode=compiled)
    if arm == "decoded_listwise_4b":
        return DecodedListwisePredictor(model_id="Qwen/Qwen3.5-4B", device=device, compile_decode=compiled)
    raise ValueError(f"Unsupported predictor arm: {arm}")


def run_frozen_4b_wave3_adasparse(
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    first_stage_top50: List[List[int]],
    device: str,
    save_path: Path,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    meta = get_2wiki_dev_slice(bank_pkg, start=500, end=1500)
    if limit:
        meta = meta[:limit]
        first_stage_top50 = first_stage_top50[:limit]
    assert_no_reserve_half2([m["item_id"] for m in meta], context="stage0_frozen_4b_wave3_adasparse")

    bp = bank_pkg["bank_passages"]
    pred4b = Frozen4BPrefillPredictor(device=device, mode="frozen_b2")
    t0 = time.time()
    records: List[Dict[str, Any]] = []
    sel_passages: List[List[str]] = []

    for i, m in enumerate(meta):
        q = str(m["question"])
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        p1_pair = [int(first_stage_top50[i][0]), int(first_stage_top50[i][1])]
        kept, ms = pred4b.extract_wave3_adasparse_2passage(q, bp[p1_pair[0]], bp[p1_pair[1]], bm25=bm25)
        tw = terms_from_kept(q, kept, beta=float(ADA_CFG["beta_sparse"]))
        res = search_bm25_topL_scores(bm25, tw, L=20, exclude=p1_pair)
        p2_pair = [d for d, _ in res[:2]]
        if len(p2_pair) < 2:
            p2_pair = bm25.search_text_topk(q, k=2, exclude=p1_pair)
        u4 = p1_pair + p2_pair
        u4_set = set(u4)
        ch = int(g1 in u4_set and g2 in u4_set)
        records.append(
            {
                "item_id": str(m["item_id"]),
                "gold_bank_pair": [g1, g2],
                "p1_pids": p1_pair,
                "p2_pids": p2_pair,
                "final_selected_pids": u4,
                "final_chain_hit": ch,
                "turn1_chain_hit": int(g1 in set(p1_pair) and g2 in set(p1_pair)),
                "turn2_chain_hit": ch,
                "bridge_terms": [[w, round(float(wt), 5)] for w, wt in kept],
                "latency_ms": round(float(ms), 3),
            }
        )
        sel_passages.append([bp[pid] for pid in u4])
        if (i + 1) % 200 == 0 or (i + 1) == len(meta):
            print(
                f"  [Frozen 4B Wave-3 AdaSparse] {i + 1}/{len(meta)} "
                f"chain={100.0 * np.mean([r['final_chain_hit'] for r in records]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    ans_rows = evaluate_answerer_on_selections(
        model=pred4b.model,
        tok=pred4b.tok,
        model_id="Qwen/Qwen3.5-4B",
        questions=[str(m["question"]) for m in meta],
        aliases_list=[list(m.get("aliases") or [m["answer"]]) for m in meta],
        selected_passages_list=sel_passages,
        device=torch.device(device),
        batch_size=16,
    )
    for rec, ar in zip(records, ans_rows):
        rec["final_em_hit"] = ar["em_hit"]
        rec["final_f1"] = ar["f1"]
        rec["final_prompt_toks"] = ar["prompt_toks"]
        rec["pred_ans"] = ar["pred_ans"]

    summary = {
        "n": len(records),
        "retriever": "bm25",
        "final_chain_pct": round(100.0 * float(np.mean([r["final_chain_hit"] for r in records])), 3),
        "final_e2e_em_pct": round(100.0 * float(np.mean([r["final_em_hit"] for r in records])), 3),
        "final_e2e_f1_pct": round(100.0 * float(np.mean([r["final_f1"] for r in records])), 3),
        "mean_final_prompt_toks": round(float(np.mean([r["final_prompt_toks"] for r in records])), 1),
        "latency_ms": summarize_latency_ms([r["latency_ms"] for r in records]),
    }
    payload = {
        "arm": "frozen_4b_wave3_adasparse",
        "regime": "B",
        "retriever": "bm25",
        "slice": [500, 500 + len(meta)],
        "answerer_model_id": "Qwen/Qwen3.5-4B",
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    del pred4b
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return payload


def run_frozen_4b_anchored_regime_b(
    predictor: Frozen4BPrefillPredictor,
    bank_pkg: Dict[str, Any],
    bm25: FastSparseBM25,
    first_stage_top50: List[List[int]],
    retriever_name: str,
    dense_index: Optional[DenseBGEM3Index],
    bge_encoder: Optional[Any],
    save_path: Path,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    meta = get_2wiki_dev_slice(bank_pkg, start=500, end=1500)
    if limit:
        meta = meta[:limit]
        first_stage_top50 = first_stage_top50[:limit]
    assert_no_reserve_half2([m["item_id"] for m in meta], context=f"stage0_anchored_{predictor.name}_{retriever_name}")

    bp = bank_pkg["bank_passages"]
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    for i, m in enumerate(meta):
        q = str(m["question"])
        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
        p1_pair = [int(first_stage_top50[i][0]), int(first_stage_top50[i][1])]

        kept, ms1 = predictor.extract_wave3_adasparse_2passage(q, bp[p1_pair[0]], bp[p1_pair[1]], bm25=bm25)
        if retriever_name == "bge_m3" and dense_index is not None and bge_encoder is not None:
            q2_str = format_turn2_dense_query(q, kept)
            q2_vec = bge_encoder.encode_texts([q2_str], batch_size=1)
            cands_batch, _ = dense_index.search_vectors_topk(q2_vec, k=20, exclude=[p1_pair])
            cands20 = [int(x) for x in cands_batch[0]]
        else:
            tw = terms_from_kept(q, kept, beta=float(ADA_CFG["beta_sparse"]))
            res = search_bm25_topL_scores(bm25, tw, L=20, exclude=p1_pair)
            cands20 = [d for d, _ in res[:20]]
            if len(cands20) < 2:
                cands20 = bm25.search_text_topk(q, k=20, exclude=p1_pair)

        sc2, ms2 = predictor.predict_anchored_second_read(
            question=q,
            p1_pair_texts=[bp[p1_pair[0]], bp[p1_pair[1]]],
            candidates=[bp[c] for c in cands20],
            snip_words=52,
        )
        top2_local = select_topk_indices(sc2, k=min(2, len(cands20)))
        p2_pair = [cands20[j] for j in top2_local]
        u4 = p1_pair + p2_pair
        u4_set = set(u4)
        u20_set = set(p1_pair) | set(cands20)

        t1_ch = int(g1 in set(p1_pair) and g2 in set(p1_pair))
        final_ch = int(g1 in u4_set and g2 in u4_set)
        records.append(
            {
                "item_id": str(m["item_id"]),
                "gold_bank_pair": [g1, g2],
                "p1_pids": p1_pair,
                "p2_pids": p2_pair,
                "cands20_ceiling": int(g1 in u20_set and g2 in u20_set),
                "turn1_selected_pids": p1_pair,
                "turn1_k4_pids": [int(x) for x in first_stage_top50[i][:4]],
                "final_selected_pids": u4,
                "turn1_chain_hit": t1_ch,
                "turn2_chain_hit": final_ch,
                "final_chain_hit": final_ch,
                "bridge_terms": [[w, round(float(wt), 5)] for w, wt in kept],
                "turn1_latency_ms": round(float(ms1), 3),
                "turn2_latency_ms": round(float(ms2), 3),
            }
        )
        if (i + 1) % 200 == 0 or (i + 1) == len(meta):
            print(
                f"  [Anchored Regime B | {predictor.name} | {retriever_name}] {i + 1}/{len(meta)} "
                f"ceil20={100.0 * np.mean([r['cands20_ceiling'] for r in records]):.2f}% "
                f"final={100.0 * np.mean([r['final_chain_hit'] for r in records]):.2f}% ({time.time() - t0:.1f}s)",
                flush=True,
            )

    summary = {
        "n": len(records),
        "retriever": retriever_name,
        "cands20_ceiling_pct": round(100.0 * float(np.mean([r["cands20_ceiling"] for r in records])), 3),
        "turn1_chain_pct": round(100.0 * float(np.mean([r["turn1_chain_hit"] for r in records])), 3),
        "turn2_chain_pct": round(100.0 * float(np.mean([r["final_chain_hit"] for r in records])), 3),
        "final_chain_pct": round(100.0 * float(np.mean([r["final_chain_hit"] for r in records])), 3),
        "turn1_latency_ms": summarize_latency_ms([r["turn1_latency_ms"] for r in records]),
        "turn2_latency_ms": summarize_latency_ms([r["turn2_latency_ms"] for r in records]),
    }
    payload = {
        "arm": predictor.name,
        "regime": "B",
        "protocol": "anchored_2pass_second_read_snip52",
        "retriever": retriever_name,
        "slice": [500, 500 + len(meta)],
        "elapsed_s": round(time.time() - t0, 2),
        "summary": summary,
        "items": records,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0: Evaluate baseline rerankers & controllers")
    ap.add_argument("--arms", nargs="+", choices=ALL_ARMS, required=True)
    ap.add_argument("--datasets", nargs="+", choices=ALL_DATASETS, default=["musique_dev", "hotpotqa_val", "2wiki_dev"])
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage0"))
    ap.add_argument("--limit", type=int, default=None, help="Optional cap for quick smoke tests")
    ap.add_argument("--eval-order-invariance", action="store_true")
    ap.add_argument("--order-n", type=int, default=300, help="Number of items for 3-shuffle diagnostic")
    ap.add_argument("--compiled", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    need_bank = any(d.startswith("regime_b_") for d in args.datasets) or ("frozen_4b_wave3_adasparse" in args.arms)
    bank_pkg = None
    bm25 = None
    oc_dir = get_data_cache_dir("open_corpus")
    if need_bank:
        bank_pkg = load_2wiki_dev_open_corpus_bank()
        bm25 = FastSparseBM25(bank_pkg["bank_passages"], verbose=True)

    for arm in args.arms:
        print(f"\n{'=' * 72}\nSTAGE 0 ARM: {arm} (device={args.device})\n{'=' * 72}", flush=True)
        if arm == "frozen_4b_wave3_adasparse":
            assert bank_pkg is not None and bm25 is not None
            bm25_rec = json.loads((oc_dir / "2wiki_500_1500_bm25_top50.json").read_text(encoding="utf-8"))
            out_p = args.out_dir / "regime_b_bm25_frozen_4b_wave3_adasparse.json"
            if out_p.exists() and not args.force:
                print(f"  [SKIP] {out_p} already exists.", flush=True)
            else:
                run_frozen_4b_wave3_adasparse(bank_pkg, bm25, bm25_rec["top50_ids"], args.device, out_p, limit=args.limit)
            continue

        predictor = _build_predictor(arm, device=args.device, compiled=args.compiled)
        for ds in args.datasets:
            out_p = args.out_dir / f"{ds}_{predictor.name}.json"
            if out_p.exists() and not args.force:
                print(f"  [SKIP] {out_p} already exists.", flush=True)
                continue

            if ds in ("musique_dev", "hotpotqa_val", "2wiki_dev"):
                items = _load_regime_a_dataset(ds, limit=args.limit)
                res = evaluate_regime_a(predictor, items, save_path=out_p, bm25=bm25)
                print(f"  [DONE] {out_p.name} -> {json.dumps(res['summary'])}", flush=True)

                if args.eval_order_invariance and ds in ("musique_dev", "2wiki_dev"):
                    oi_p = args.out_dir / f"order_invariance_{ds}_{predictor.name}.json"
                    if not oi_p.exists() or args.force:
                        oi = evaluate_order_invariance(predictor, items[: args.order_n], save_path=oi_p, bm25=bm25)
                        print(f"  [ORDER-INV] {oi_p.name} -> {json.dumps(oi['summary'])}", flush=True)
            elif ds in ("regime_b_bm25", "regime_b_bge_m3"):
                assert bank_pkg is not None and bm25 is not None
                ret = "bm25" if ds == "regime_b_bm25" else "bge_m3"
                fs_path = oc_dir / f"2wiki_500_1500_{ret}_top50.json"
                if not fs_path.exists():
                    raise FileNotFoundError(f"Missing first-stage cache {fs_path}. Run stage0_build_indices.py first.")
                fs_rec = json.loads(fs_path.read_text(encoding="utf-8"))
                top50 = fs_rec["top50_ids"][: args.limit] if args.limit else fs_rec["top50_ids"]
                dense_idx = None
                bge_enc = None
                if ret == "bge_m3":
                    emb_npy = oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy"
                    dense_idx = DenseBGEM3Index(emb_npy, device=args.device)
                    bge_enc = predictor if isinstance(predictor, BGEM3PoolPredictor) else BGEM3PoolPredictor(device=args.device)
                if isinstance(predictor, Frozen4BPrefillPredictor):
                    res = run_frozen_4b_anchored_regime_b(
                        predictor=predictor,
                        bank_pkg=bank_pkg,
                        bm25=bm25,
                        first_stage_top50=top50,
                        retriever_name=ret,
                        dense_index=dense_idx,
                        bge_encoder=bge_enc,
                        save_path=out_p,
                        limit=args.limit,
                    )
                else:
                    res = evaluate_regime_b_open_corpus(
                        predictor=predictor,
                        bank_pkg=bank_pkg,
                        first_stage_top50=top50,
                        retriever_name=ret,
                        bm25=bm25,
                        dense_index=dense_idx,
                        bge_encoder=bge_enc,
                        save_path=out_p,
                        slice_start=500,
                        slice_end=500 + len(top50),
                    )
                if bge_enc is not None and bge_enc is not predictor:
                    del bge_enc
                if dense_idx is not None:
                    del dense_idx
                print(f"  [DONE] {out_p.name} -> chain_t1={res['summary']['turn1_chain_pct']}% chain_t2={res['summary']['turn2_chain_pct']}%", flush=True)

        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
