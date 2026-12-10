#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.locks import assert_pool_no_reserve_half2
from scry.data.pools import build_controlled_sufficiency_eval_pool, load_musique_pools
from scry.models.scry_model import ScryConfig, ScryModel
from scry.models.tokens import VALID_ORDER_MODES
from scry.train.calibration import calibrate_scry_on_id_dev
from scry.train.schedule import load_stage1_training_schedule
from scry.train.trainer import TrainConfig, train_scry


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Scry-0.8B / Scry-4B end-to-end.")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=str, required=True)
    p.add_argument(
        "--ablation-1a-layer-staged",
        action="store_true",
        help="Enable Ablation 1A cumulative layer-staged hop targets (early {H1}, mid {H1,H2}, late Y+).",
    )
    p.add_argument(
        "--mix-hotpot-20k",
        action="store_true",
        help="Enable Stage-1 secondary mix (+20K balanced HotpotQA-train).",
    )
    p.add_argument(
        "--order-mode",
        type=str,
        default="standard",
        choices=list(VALID_ORDER_MODES),
        help="Candidate order-invariance mode (standard | query_prefix_repeat | block_diag_flex).",
    )
    p.add_argument("--attn-implementation", type=str, default="sdpa")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro-batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=8)
    p.add_argument("--lr-backbone", type=float, default=2e-5)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-ratio", type=float, default=0.05)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--margin-weight", type=float, default=0.5)
    p.add_argument("--member-bce-weight", type=float, default=0.5)
    p.add_argument("--suff-weight", type=float, default=1.0)
    p.add_argument("--span-weight", type=float, default=0.5)
    p.add_argument("--span-pos-weight", type=float, default=20.0)
    p.add_argument("--ablation-1a-weight", type=float, default=0.5)
    p.add_argument("--max-cand-tokens", type=int, default=256)
    p.add_argument("--max-query-tokens", type=int, default=128)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    p.add_argument("--no-calibrate-id-dev", action="store_true")
    p.add_argument("--cal-max-items", type=int, default=None)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32
    device = torch.device(args.device)

    train_items = load_stage1_training_schedule(
        seed=args.seed,
        mix_hotpot_20k=args.mix_hotpot_20k,
        expected_k=20,
    )

    scry_cfg = ScryConfig(
        model_id=args.model_id,
        order_mode=args.order_mode,
        ablation_1a_layer_staged=args.ablation_1a_layer_staged,
        max_cand_tokens=args.max_cand_tokens,
        max_query_tokens=args.max_query_tokens,
        attn_implementation=args.attn_implementation,
    )
    model = ScryModel.from_pretrained(scry_cfg, dtype=dtype, device=device)

    train_cfg = TrainConfig(
        seed=args.seed,
        epochs=args.epochs,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        lr_backbone=args.lr_backbone,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.max_grad_norm,
        margin=args.margin,
        margin_weight=args.margin_weight,
        member_bce_weight=args.member_bce_weight,
        suff_weight=args.suff_weight,
        span_weight=args.span_weight,
        span_pos_weight=args.span_pos_weight,
        ablation_1a_weight=args.ablation_1a_weight,
        log_every=args.log_every,
        save_every=args.save_every,
        max_steps=args.max_steps,
        expected_k=20,
    )

    out_dir = Path(args.output_dir)
    summary = train_scry(
        model=model,
        train_items=train_items,
        output_dir=out_dir,
        cfg=train_cfg,
        extra_meta={"mix_hotpot_20k": bool(args.mix_hotpot_20k)},
    )

    if not args.no_calibrate_id_dev:
        msq_dev = load_musique_pools(split="validation", seed=42, target_k=20)
        assert_pool_no_reserve_half2(msq_dev, context="id_calibration_msq_dev")
        msq_suff_dev = build_controlled_sufficiency_eval_pool(msq_dev, seed=12345, target_k=20)
        cal = calibrate_scry_on_id_dev(
            model=model,
            dev_items=msq_dev,
            suff_dev_items=msq_suff_dev,
            max_items=args.cal_max_items,
        )
        torch.save(model.heads.state_dict(), out_dir / "final" / "scry_heads.pt")
        with open(out_dir / "id_calibration.json", "w", encoding="utf-8") as f:
            json.dump(cal, f, indent=2)
        summary["id_calibration"] = cal
        with open(out_dir / "train_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
