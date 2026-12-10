#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.bm25 import FastSparseBM25
from scry.data.locks import (
    EXPECTED_RESERVE_HALF2_SHA256,
    assert_no_reserve_half2,
    load_split_manifest,
)
from scry.data.open_corpus import (
    DenseBGEM3Index,
    get_2wiki_dev_slice,
    get_data_cache_dir,
    load_2wiki_dev_open_corpus_bank,
    save_first_stage_cache,
)
from scry.data.pools import (
    build_controlled_sufficiency_eval_pool,
    get_hotpotqa_train_titles,
    load_2wiki_dev_500_1500,
    load_hotpotqa_val_500,
    load_musique_pools,
)


def build_bge_m3_bank_embeddings(
    passages: List[str],
    out_npy: Path,
    device: str = "cuda:0",
    batch_size: int = 512,
    max_length: int = 256,
    force: bool = False,
) -> Path:
    if out_npy.exists() and not force:
        arr = np.load(out_npy, mmap_mode="r")
        if arr.shape[0] == len(passages):
            print(f"[BGE-M3 Bank] Reusing existing embeddings {out_npy} shape={arr.shape}", flush=True)
            return out_npy

    from scry.eval.baselines import BGEM3PoolPredictor

    t0 = time.time()
    out_npy.parent.mkdir(parents=True, exist_ok=True)
    enc = BGEM3PoolPredictor(device=device, dtype=torch.bfloat16, max_length=max_length)
    n = len(passages)
    tmp_path = out_npy.with_suffix(".tmp.npy")
    mmap = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=(n, 1024))
    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        vecs = enc.encode_texts(passages[st:ed], batch_size=batch_size, max_length=max_length)
        mmap[st:ed] = vecs.astype(np.float16)
        if (ed % 25600 == 0) or ed == n:
            dt = time.time() - t0
            print(f"  [BGE-M3 Bank] {ed:,}/{n:,} ({100.0 * ed / n:.1f}%) in {dt:.1f}s ({ed / max(dt, 1e-3):.0f} p/s)", flush=True)
    mmap.flush()
    del mmap
    tmp_path.replace(out_npy)
    print(f"[BGE-M3 Bank] Saved {out_npy} in {time.time() - t0:.1f}s", flush=True)
    return out_npy


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0: Build deterministic pools and Regime B open-corpus indices")
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage0"))
    ap.add_argument("--build-bge-index", action="store_true", help="Encode 398.4K bank with BGE-M3 on GPU")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    t_all = time.time()
    manifest = load_split_manifest()
    print(
        f"[LOCK VERIFIED] reserve_half2 N={len(manifest['reserve_half2_ids'])} "
        f"sha256={manifest['sha256']['reserve_half2_ids']} (expected {EXPECTED_RESERVE_HALF2_SHA256})",
        flush=True,
    )

    msq_dev = load_musique_pools(split="validation", seed=42, target_k=20)
    hp_val = load_hotpotqa_val_500(seed=42, target_k=20)
    hp_train_titles = get_hotpotqa_train_titles(seed=42, n_items=20000)
    w2_dev = load_2wiki_dev_500_1500(seed=42, target_k=20, hotpot_train_titles=hp_train_titles)

    pools_dir = get_data_cache_dir("pools")
    for name, src in (("musique_dev", msq_dev), ("2wiki_dev_500_1500", w2_dev)):
        sp = pools_dir / f"{name}_controlled_suff_k20_seed12345.json"
        if not sp.exists() or args.force:
            ctrl = build_controlled_sufficiency_eval_pool(src, seed=12345, target_k=20)
            sp.write_text(json.dumps(ctrl), encoding="utf-8")

    n_disjoint = sum(1 for it in w2_dev if it["meta"].get("title_disjoint_hotpot"))
    print(
        f"[Regime A Pools Ready] MuSiQue-dev={len(msq_dev)} | HotpotQA-val={len(hp_val)} | "
        f"2Wiki[500:1500]={len(w2_dev)} (title-disjoint from 20K HotpotQA-train: {n_disjoint}/{len(w2_dev)})",
        flush=True,
    )

    bank_pkg = load_2wiki_dev_open_corpus_bank()
    meta_1000 = get_2wiki_dev_slice(bank_pkg, start=500, end=1500)
    assert_no_reserve_half2([m["item_id"] for m in meta_1000], context="stage0_build_indices_2wiki")
    bp: List[str] = bank_pkg["bank_passages"]

    oc_dir = get_data_cache_dir("open_corpus")
    bm25_cache = oc_dir / "2wiki_500_1500_bm25_top50.json"
    if not bm25_cache.exists() or args.force:
        bm25 = FastSparseBM25(bp, verbose=True)
        bm25_top50 = [bm25.search_text_topk(str(m["question"]), k=50) for m in meta_1000]
        save_first_stage_cache(
            bm25_cache,
            meta=meta_1000,
            top50_ids=bm25_top50,
            retriever_name="bm25",
            extra={"bank_size": len(bp)},
        )
    bm25_rec = json.loads(bm25_cache.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "regime_b_first_stage_bm25.json").write_text(json.dumps(bm25_rec, indent=2), encoding="utf-8")
    print(
        f"[Regime B BM25] bank={len(bp):,} | top-20 ceil={bm25_rec['ceiling_top20_pct']:.2f}% | "
        f"top-50 ceil={bm25_rec['ceiling_top50_pct']:.2f}%",
        flush=True,
    )

    if args.build_bge_index:
        emb_npy = oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy"
        build_bge_m3_bank_embeddings(
            passages=bp,
            out_npy=emb_npy,
            device=args.device,
            batch_size=args.batch_size,
            force=args.force,
        )
        from scry.eval.baselines import BGEM3PoolPredictor

        bge_cache = oc_dir / "2wiki_500_1500_bge_m3_top50.json"
        if not bge_cache.exists() or args.force:
            enc = BGEM3PoolPredictor(device=args.device, dtype=torch.bfloat16, max_length=256)
            q_vecs = enc.encode_texts([str(m["question"]) for m in meta_1000], batch_size=128, max_length=256)
            del enc
            torch.cuda.empty_cache()
            dense_idx = DenseBGEM3Index(emb_npy, device=args.device)
            bge_top50, _ = dense_idx.search_vectors_topk(q_vecs, k=50)
            save_first_stage_cache(
                bge_cache,
                meta=meta_1000,
                top50_ids=bge_top50,
                retriever_name="bge_m3",
                extra={"bank_size": len(bp), "embeddings_path": str(emb_npy)},
            )
        bge_rec = json.loads(bge_cache.read_text(encoding="utf-8"))
        (args.out_dir / "regime_b_first_stage_bge_m3.json").write_text(json.dumps(bge_rec, indent=2), encoding="utf-8")
        print(
            f"[Regime B BGE-M3] bank={len(bp):,} | top-20 ceil={bge_rec['ceiling_top20_pct']:.2f}% | "
            f"top-50 ceil={bge_rec['ceiling_top50_pct']:.2f}%",
            flush=True,
        )

    print(f"[stage0_build_indices] Done in {time.time() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
