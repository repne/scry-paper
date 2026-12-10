#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from scry.data.stage2_code import load_repobench_r_test, load_swebench_lite_pools
from scry.eval.baselines import (
    BGEM3PoolPredictor,
    BGERerankerV2M3Predictor,
    JinaRerankerV3Predictor,
)
from scry.eval.stage2_eval import (
    Last2BM25CodePredictor,
    evaluate_code_standard_and_aliased,
    load_stage2_router_checkpoint,
)

CODE_ARMS = [
    "last2_bm25",
    "bge_m3",
    "bge_reranker_v2_m3",
    "jina_reranker_v3",
    "scry_0_8b",
    "scry_0_8b_bs1",
    "scry_0_8b_bidir",
    "pairwise_ce_0_8b",
]


def _build_code_predictor(
    arm: str,
    device: str,
    scry_ckpt: Optional[Path] = None,
    pairwise_ckpt: Optional[Path] = None,
) -> Any:
    if arm == "last2_bm25":
        return Last2BM25CodePredictor()
    if arm == "bge_m3":
        return BGEM3PoolPredictor(device=device, max_length=1024)
    if arm == "bge_reranker_v2_m3":
        return BGERerankerV2M3Predictor(device=device, batch_size=20, max_length=1024)
    if arm == "jina_reranker_v3":
        return JinaRerankerV3Predictor(device=device, max_doc_length=512)
    if arm in ("scry_0_8b", "scry_0_8b_bs1", "scry_0_8b_bidir"):
        if scry_ckpt is None:
            raise ValueError(f"--scry-ckpt is required for arm={arm}")
        return load_stage2_router_checkpoint(
            arm, scry_ckpt, device=device, min_query_tokens=512, compiled=False, bidir_ensemble=(arm == "scry_0_8b_bidir")
        )
    if arm == "pairwise_ce_0_8b":
        if pairwise_ckpt is None:
            raise ValueError("--pairwise-ckpt is required for arm=pairwise_ce_0_8b")
        return load_stage2_router_checkpoint("pairwise_ce_0_8b", pairwise_ckpt, device=device, min_query_tokens=512)
    raise ValueError(f"Unsupported code arm: {arm}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: Codebase Context Routing (Standard + Aliased-Path Stress Test)")
    ap.add_argument("--arms", nargs="+", choices=CODE_ARMS, required=True)
    ap.add_argument("--datasets", nargs="+", choices=["repobench_r_test", "swebench_lite"], default=["repobench_r_test", "swebench_lite"])
    ap.add_argument("--scry-ckpt", type=Path, default=None)
    ap.add_argument("--pairwise-ckpt", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage2/code"))
    ap.add_argument("--n-repobench-per-diff", type=int, default=250)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds_map: Dict[str, List[Dict[str, Any]]] = {}
    for ds in args.datasets:
        if ds == "repobench_r_test":
            items = load_repobench_r_test(n_per_difficulty=args.n_repobench_per_diff, seed=42)
        else:
            items = load_swebench_lite_pools(seed=42, target_k=20)
        ds_map[ds] = items[: args.limit] if args.limit else items

    for arm in args.arms:
        print(f"\n{'=' * 72}\nSTAGE 2 CODE ARM: {arm} (device={args.device}, eager BF16)\n{'=' * 72}", flush=True)
        predictor = _build_code_predictor(arm, device=args.device, scry_ckpt=args.scry_ckpt, pairwise_ckpt=args.pairwise_ckpt)
        for ds, items in ds_map.items():
            cmp_p = args.out_dir / f"{ds}_stress_delta_{predictor.name}.json"
            if cmp_p.exists() and not args.force:
                print(f"  [SKIP] {cmp_p.name} already exists.", flush=True)
                continue
            delta = evaluate_code_standard_and_aliased(predictor, items, out_dir=args.out_dir, dataset_tag=ds)
            print(
                f"  [DONE] {ds} | {predictor.name} | "
                f"Std Top1={delta['standard']['top1_pct']:.2f}% Hit@3={delta['standard']['hit3_pct']:.2f}% | "
                f"Aliased Top1={delta['aliased']['top1_pct']:.2f}% Hit@3={delta['aliased']['hit3_pct']:.2f}% | "
                f"ΔTop1={delta['tango_aliased_vs_standard_top1']['diff_pp']:+.2f} pp",
                flush=True,
            )
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
