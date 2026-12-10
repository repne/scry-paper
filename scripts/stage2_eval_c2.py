#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any, Optional

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from scry.data.stage2_code import load_c2_spec_vs_draft_items
from scry.eval.baselines import (
    BGEM3PoolPredictor,
    BGERerankerV2M3Predictor,
    JinaRerankerV3Predictor,
)
from scry.eval.stage2_eval import (
    FrozenQwen08BC2Predictor,
    WordOverlapC2Predictor,
    evaluate_c2_specificity,
    load_stage2_router_checkpoint,
)

C2_ARMS = [
    "word_overlap",
    "frozen_qwen35_0_8b",
    "scry_0_8b_backbone_c2",
    "scry_0_8b_w_weighted_c2",
    "bge_m3",
    "bge_reranker_v2_m3",
    "jina_reranker_v3",
    "scry_0_8b",
    "scry_0_8b_bs1",
    "scry_0_8b_bidir",
    "pairwise_ce_0_8b",
]


def _build_c2_predictor(
    arm: str,
    device: str,
    scry_ckpt: Optional[Path] = None,
    pairwise_ckpt: Optional[Path] = None,
) -> Any:
    if arm == "word_overlap":
        return WordOverlapC2Predictor()
    if arm == "frozen_qwen35_0_8b":
        return FrozenQwen08BC2Predictor(device=device)
    if arm == "scry_0_8b_backbone_c2":
        if scry_ckpt is None:
            raise ValueError("--scry-ckpt is required for arm=scry_0_8b_backbone_c2")
        return FrozenQwen08BC2Predictor.from_scry_checkpoint(
            scry_ckpt, device=device, name="scry_0_8b_backbone_c2", use_learned_head_weights=False
        )
    if arm == "scry_0_8b_w_weighted_c2":
        if scry_ckpt is None:
            raise ValueError("--scry-ckpt is required for arm=scry_0_8b_w_weighted_c2")
        return FrozenQwen08BC2Predictor.from_scry_checkpoint(
            scry_ckpt, device=device, name="scry_0_8b_w_weighted_c2", use_learned_head_weights=True
        )
    if arm == "bge_m3":
        return BGEM3PoolPredictor(device=device)
    if arm == "bge_reranker_v2_m3":
        return BGERerankerV2M3Predictor(device=device, batch_size=20)
    if arm == "jina_reranker_v3":
        return JinaRerankerV3Predictor(device=device)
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
    raise ValueError(f"Unsupported C2 arm: {arm}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2: C2 Specificity Check (Omissions vs Contradictions)")
    ap.add_argument("--arms", nargs="+", choices=C2_ARMS, required=True)
    ap.add_argument("--scry-ckpt", type=Path, default=None)
    ap.add_argument("--pairwise-ckpt", type=Path, default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage2/c2"))
    ap.add_argument("--n-total", type=int, default=300)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    items = load_c2_spec_vs_draft_items(n_total=args.n_total, seed=2026)

    for arm in args.arms:
        predictor = _build_c2_predictor(arm, device=args.device, scry_ckpt=args.scry_ckpt, pairwise_ckpt=args.pairwise_ckpt)
        out_p = args.out_dir / f"c2_{predictor.name}.json"
        if out_p.exists() and not args.force:
            print(f"[SKIP] {out_p.name} already exists.", flush=True)
        else:
            res = evaluate_c2_specificity(predictor, items, save_path=out_p)
            s = res["summary"]
            print(
                f"[C2 | {predictor.name:20s}] Omission={s['omission_acc_pct']:.2f}% | "
                f"Contradiction={s['contradiction_acc_pct']:.2f}% | Overall={s['overall_acc_pct']:.2f}%",
                flush=True,
            )
        del predictor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
