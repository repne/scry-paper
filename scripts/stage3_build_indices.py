#!/usr/bin/env python3

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.data.bm25 import FastSparseBM25
from scry.data.code_locks import assert_no_swe_sealed
from scry.data.open_corpus import DenseBGEM3Index, get_data_cache_dir
from scry.data.stage3_unseal import (
    STAGE3_LOCKED_CKPT_REL,
    build_reserve_half2_controlled_sufficiency_pools,
    build_reserve_half2_unrooted_d20_pools,
    unseal_stage3_reserve_half2,
)
from scry.eval.metrics import summarize_latency_ms
from scry.eval.stage2_eval import _write_json
from scripts.stage0_build_indices import build_bge_m3_bank_embeddings


def _save_stage3_first_stage(
    meta: List[Dict[str, Any]],
    top50_ids: List[List[int]],
    retriever_name: str,
    query_lats_ms: List[float],
    cache_path: Path,
    results_summary_path: Path,
) -> Dict[str, Any]:
    assert_no_swe_sealed([str(m["item_id"]) for m in meta], context=f"stage3_first_stage:{retriever_name}")
    c20 = [
        int(int(m["gold_bank_pair"][0]) in set(row[:20]) and int(m["gold_bank_pair"][1]) in set(row[:20]))
        for m, row in zip(meta, top50_ids)
    ]
    c50 = [
        int(int(m["gold_bank_pair"][0]) in set(row[:50]) and int(m["gold_bank_pair"][1]) in set(row[:50]))
        for m, row in zip(meta, top50_ids)
    ]
    summary = {
        "n": len(meta),
        "retriever": retriever_name,
        "dataset": "2wiki_reserve_half2",
        "top20_chain_ceiling_pct": round(100.0 * float(np.mean(c20)), 3),
        "top50_chain_ceiling_pct": round(100.0 * float(np.mean(c50)), 3),
        "query_latency_ms": summarize_latency_ms(query_lats_ms) if query_lats_ms else None,
    }
    _write_json(cache_path, {"summary": summary, "item_ids": [str(m["item_id"]) for m in meta], "top50_ids": top50_ids})
    _write_json(results_summary_path, {"evaluation": "stage3_first_stage", "summary": summary})
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: Build sealed reserve_half2 (~398.5K) BM25 & BGE-M3 indices")
    ap.add_argument("--ckpt-dir", type=Path, default=STAGE3_LOCKED_CKPT_REL)
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage3"))
    ap.add_argument("--build-bge-index", action="store_true", help="Encode ~398.5K reserve_half2 bank with BGE-M3 on GPU")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_p = args.out_dir / "stage3_unseal_receipt.json"
    s3_cache = get_data_cache_dir("stage3_sealed")

    bank_pkg = unseal_stage3_reserve_half2(ckpt_dir=args.ckpt_dir, receipt_path=receipt_p)
    meta = bank_pkg["meta"]
    bp = bank_pkg["bank_passages"]
    print(f"[Stage 3 Bank] N={len(meta)} | Bank={len(bp):,} | Receipt={receipt_p}", flush=True)

    bm25 = FastSparseBM25(bp, verbose=True)
    bm25_cache = s3_cache / "reserve_half2_bm25_top50.json"
    if not bm25_cache.exists() or args.force:
        top50_bm25: List[List[int]] = []
        q_lats: List[float] = []
        for m in meta:
            t0 = time.perf_counter()
            hits = [int(x) for x in bm25.search_text_topk(str(m["question"]), k=50)]
            q_lats.append(1000.0 * (time.perf_counter() - t0))
            top50_bm25.append(hits)
        s_bm = _save_stage3_first_stage(
            meta, top50_bm25, "bm25", q_lats, bm25_cache, args.out_dir / "first_stage_bm25.json"
        )
        print(f"[Stage 3 BM25 First-Stage] {s_bm}", flush=True)

    d20_items = build_reserve_half2_unrooted_d20_pools(
        ckpt_dir=args.ckpt_dir, bank_pkg=bank_pkg, bm25=bm25, seed=42, target_k=20, receipt_path=receipt_p
    )
    suff_items = build_reserve_half2_controlled_sufficiency_pools(d20_items, seed=12345, target_k=20)
    print(f"[Stage 3 Pools] d=20 N={len(d20_items)} | controlled_suff N={len(suff_items)}", flush=True)

    if args.build_bge_index:
        emb_npy = s3_cache / "reserve_half2_bank_bge_m3_fp16.npy"
        build_bge_m3_bank_embeddings(
            bp, emb_npy, device=args.device, batch_size=args.batch_size, max_length=256, force=args.force
        )
        bge_cache = s3_cache / "reserve_half2_bge_m3_top50.json"
        if not bge_cache.exists() or args.force:
            from scry.eval.baselines import BGEM3PoolPredictor

            enc = BGEM3PoolPredictor(device=args.device, dtype=torch.bfloat16, max_length=256)
            dense_idx = DenseBGEM3Index(emb_npy, device=args.device)
            qs = [str(m["question"]) for m in meta]
            q_vecs = enc.encode_texts(qs, batch_size=256, max_length=256)
            t_q0 = time.perf_counter()
            top50_arr, _ = dense_idx.search_vectors_topk(q_vecs, k=50)
            avg_q_ms = 1000.0 * (time.perf_counter() - t_q0) / max(1, len(meta))
            top50_bge = [[int(x) for x in row] for row in top50_arr]
            q_lats_bge = [avg_q_ms] * len(meta)
            s_bge = _save_stage3_first_stage(
                meta, top50_bge, "bge_m3", q_lats_bge, bge_cache, args.out_dir / "first_stage_bge_m3.json"
            )
            print(f"[Stage 3 BGE-M3 First-Stage] {s_bge}", flush=True)

    print(f"[Stage 3 Build Indices Complete] elapsed={time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
