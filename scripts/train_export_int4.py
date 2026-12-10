#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.code_locks import assert_pool_stage2_locks
from scry.data.locks import sha256_id_list
from scry.data.pools import get_hotpotqa_train_titles, load_2wiki_dev_500_1500, load_musique_pools
from scry.eval.answerer import evaluate_answerer_on_selections, load_frozen_answerer
from scry.eval.harness import evaluate_regime_a
from scry.eval.metrics import paired_binary_noninferiority
from scry.sdk.quantization import (
    DEFAULT_INT4_GROUP_SIZE,
    DEFAULT_QUANT_PRESET,
    QUANT_FORMAT_VERSION,
    VALID_QUANT_PRESETS,
    compute_module_storage_bytes,
    quantize_scry_model_int4,
    save_quantized_scry_checkpoint,
)
from scry.sdk.router import ScryRouter

DEFAULT_LOCKED_STAGE2_CKPT = "results/stage2/scry_0.8b_omni_seed42/final"
DEFAULT_SDK_OUT_ROOT = "results/stage3/sdk"
DEFAULT_PARITY_ANSWERER = "Qwen/Qwen3.5-4B"

EXPECTED_BACKBONE_SHA256 = "7e37a9f88f658936bb41edf6f8c8be72599638d5ec4e87b67c5589e2c5db17cc"
EXPECTED_HEADS_SHA256 = "e95fa867b944d74f95eb35132e98f2ddf7ca22550e86c6da41ef760f028641c8"
EXPECTED_ID_CAL_SHA256 = "f98ca97f2c178a12c6502adf3e88a2035acfeb79f1120b80f339f57527765dba"

EXPECTED_FROZEN_THRESHOLDS: Dict[str, Any] = {
    "order_mode": "query_prefix_repeat",
    "tau_sel": 0.002,
    "tau_stop": 0.4081632653061224,
    "bayes_tau_stop_equiv": 0.6741573160916109,
    "suff_temperature": 2.6825887980047516,
    "suff_bias": 1.723857460227857,
}


def sha256_file(path: str | Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def dir_size_bytes(root: str | Path) -> int:
    total = 0
    for p in Path(root).rglob("*"):
        if p.is_file():
            total += int(p.stat().st_size)
    return total


def verify_locked_stage2_checkpoint(
    ckpt_dir: str | Path,
    expected_backbone_sha256: str = EXPECTED_BACKBONE_SHA256,
    expected_heads_sha256: str = EXPECTED_HEADS_SHA256,
    expected_id_cal_sha256: str = EXPECTED_ID_CAL_SHA256,
    expected_thresholds: Optional[Dict[str, Any]] = None,
    tol: float = 1e-5,
) -> Dict[str, Any]:
    cdir = Path(ckpt_dir)
    exp_thr = dict(EXPECTED_FROZEN_THRESHOLDS if expected_thresholds is None else expected_thresholds)

    bb_path = cdir / "backbone" / "model.safetensors"
    heads_path = cdir / "scry_heads.pt"
    cal_path = cdir / "id_calibration.json"
    cfg_path = cdir / "scry_config.json"

    for req_p in (bb_path, heads_path, cal_path, cfg_path):
        if not req_p.is_file():
            raise FileNotFoundError(f"Missing required locked checkpoint file: {req_p}")

    actual_bb_sha = sha256_file(bb_path)
    actual_heads_sha = sha256_file(heads_path)
    actual_cal_sha = sha256_file(cal_path)

    if actual_bb_sha != expected_backbone_sha256:
        raise ValueError(
            f"Locked backbone SHA-256 mismatch at {bb_path}: "
            f"actual={actual_bb_sha} != expected={expected_backbone_sha256}"
        )
    if actual_heads_sha != expected_heads_sha256:
        raise ValueError(
            f"Locked scry_heads.pt SHA-256 mismatch at {heads_path}: "
            f"actual={actual_heads_sha} != expected={expected_heads_sha256}"
        )
    if actual_cal_sha != expected_id_cal_sha256:
        raise ValueError(
            f"Locked id_calibration.json SHA-256 mismatch at {cal_path}: "
            f"actual={actual_cal_sha} != expected={expected_id_cal_sha256}"
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if str(cfg.get("order_mode")) != str(exp_thr["order_mode"]):
        raise ValueError(
            f"Locked order_mode mismatch: {cfg.get('order_mode')!r} != {exp_thr['order_mode']!r}"
        )

    heads_state = torch.load(heads_path, map_location="cpu", weights_only=True)
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    checks: List[Tuple[str, float, float]] = [
        ("heads.tau_sel", float(heads_state["tau_sel"].item()), float(exp_thr["tau_sel"])),
        ("heads.tau_stop", float(heads_state["tau_stop"].item()), float(exp_thr["tau_stop"])),
        (
            "heads.suff_temperature",
            float(heads_state["suff_temperature"].item()),
            float(exp_thr["suff_temperature"]),
        ),
        (
            "heads.suff_bias",
            float(heads_state["suff_bias"].item()),
            float(exp_thr["suff_bias"]),
        ),
        (
            "cal.tau_sel",
            float(cal["tau_sel_calibration"]["tau_sel"]),
            float(exp_thr["tau_sel"]),
        ),
        (
            "cal.tau_stop",
            float(cal["tau_stop_calibration"]["tau_stop"]),
            float(exp_thr["tau_stop"]),
        ),
        (
            "cal.bayes_tau_stop_equiv",
            float(cal["bayes_prior_pi025_tau_stop_equiv"]),
            float(exp_thr["bayes_tau_stop_equiv"]),
        ),
        (
            "cal.suff_temperature",
            float(cal["suff_temperature_calibration"]["temperature"]),
            float(exp_thr["suff_temperature"]),
        ),
        (
            "cal.suff_bias",
            float(cal["suff_temperature_calibration"]["bias"]),
            float(exp_thr["suff_bias"]),
        ),
    ]
    for label, actual_v, exp_v in checks:
        if not math.isfinite(actual_v) or abs(actual_v - exp_v) > float(tol):
            raise ValueError(
                f"Locked threshold mismatch for {label}: actual={actual_v:.8f} != expected={exp_v:.8f} (tol={tol})"
            )

    if cal.get("zero_2wiki_calibration") is not True:
        raise ValueError(f"Expected zero_2wiki_calibration=True in {cal_path}")

    return {
        "checkpoint_dir": str(cdir),
        "backbone_safetensors_sha256": actual_bb_sha,
        "scry_heads_pt_sha256": actual_heads_sha,
        "id_calibration_json_sha256": actual_cal_sha,
        "order_mode": str(cfg["order_mode"]),
        "tau_sel": float(heads_state["tau_sel"].item()),
        "tau_stop": float(heads_state["tau_stop"].item()),
        "bayes_tau_stop_equiv": float(cal["bayes_prior_pi025_tau_stop_equiv"]),
        "suff_temperature": float(heads_state["suff_temperature"].item()),
        "suff_bias": float(heads_state["suff_bias"].item()),
        "zero_2wiki_calibration": True,
    }


def export_bf16_sdk_byte_exact(
    src_ckpt_dir: str | Path,
    bf16_out_dir: str | Path,
    lock_receipt: Dict[str, Any],
) -> Dict[str, Any]:
    src = Path(src_ckpt_dir)
    dst = Path(bf16_out_dir)
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    shutil.copytree(src / "backbone", dst / "backbone")
    if (src / "tokenizer").is_dir():
        shutil.copytree(src / "tokenizer", dst / "tokenizer")
    for fname in ("scry_config.json", "scry_heads.pt", "id_calibration.json"):
        shutil.copy2(src / fname, dst / fname)

    total_bytes = dir_size_bytes(dst)
    bb_bytes = int((dst / "backbone" / "model.safetensors").stat().st_size)
    manifest = {
        "sdk_version": "scry_sdk_v1",
        "quantization": "none",
        "default_runtime": "eager_bf16",
        "default_mode": "fast",
        "supported_modes": ["fast", "order_invariant"],
        "source_lock": lock_receipt,
        "weights_bytes": bb_bytes,
        "weights_mb": round(bb_bytes / (1024.0 * 1024.0), 3),
        "total_dir_bytes": total_bytes,
        "total_dir_mb": round(total_bytes / (1024.0 * 1024.0), 3),
    }
    with open(dst / "sdk_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_id_gptq_calibration_pools(
    n_items: int = 128,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    pools = load_musique_pools(split="train", seed=int(seed), target_k=20)
    cal = list(pools[: int(n_items)])
    assert_pool_stage2_locks(cal, context="stage3_int4_gptq_id_cal_musique_train")
    for idx, it in enumerate(cal):
        ds = str(it.get("dataset", "")).lower()
        if "2wiki" in ds or "musique" not in ds:
            raise ValueError(
                f"GPTQ calibration item {idx} must be strictly ID MuSiQue-train (got dataset={ds!r})"
            )
    cal_ids = [str(it["item_id"]) for it in cal]
    cal_meta = {
        "gptq_calibration_dataset": "musique_train",
        "gptq_calibration_n_items": len(cal),
        "gptq_calibration_seed": int(seed),
        "gptq_calibration_ids_sha256": sha256_id_list(cal_ids),
        "zero_2wiki_calibration": True,
    }
    return cal, cal_meta


def export_int4_sdk(
    src_ckpt_dir: str | Path,
    int4_out_dir: str | Path,
    lock_receipt: Dict[str, Any],
    group_size: int = DEFAULT_INT4_GROUP_SIZE,
    quant_preset: str = DEFAULT_QUANT_PRESET,
    gptq_cal_items: int = 128,
    gptq_cal_seed: int = 42,
    device: Optional[torch.device | str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    router = ScryRouter.from_pretrained(
        src_ckpt_dir,
        quantization="none",
        mode="fast",
        device=device,
        dtype=torch.bfloat16,
        local_files_only=True,
    )
    bf16_mem = compute_module_storage_bytes(router.model)

    cal_pools: Optional[List[Dict[str, Any]]] = None
    cal_meta: Dict[str, Any] = {
        "gptq_calibration_dataset": None,
        "gptq_calibration_n_items": 0,
        "gptq_calibration_seed": int(gptq_cal_seed),
        "gptq_calibration_ids_sha256": None,
        "zero_2wiki_calibration": True,
    }
    if quant_preset in ("gptq_w4w8", "gptq_w4w8_gdn8", "int4_gptq_all") and int(gptq_cal_items) > 0:
        cal_pools, cal_meta = load_id_gptq_calibration_pools(
            n_items=int(gptq_cal_items), seed=int(gptq_cal_seed)
        )
        print(
            f"[GPTQ CAL] Loaded {cal_meta['gptq_calibration_n_items']} strictly ID MuSiQue-train pools "
            f"(seed={cal_meta['gptq_calibration_seed']}, zero_2wiki=True, sha={cal_meta['gptq_calibration_ids_sha256'][:12]}...)",
            flush=True,
        )

    quant_meta = quantize_scry_model_int4(
        router.model,
        group_size=group_size,
        quant_preset=quant_preset,
        cal_items=cal_pools,
        gptq_max_cal_items=int(gptq_cal_items),
    )
    quant_meta.update(cal_meta)
    int4_mem = compute_module_storage_bytes(router.model)

    dst = Path(int4_out_dir)
    if dst.exists():
        shutil.rmtree(dst)

    manifest_extra = {
        "sdk_version": "scry_sdk_v1",
        "quantization": "int4",
        "quant_preset": str(quant_preset),
        "quant_format": QUANT_FORMAT_VERSION,
        "group_size": int(group_size),
        "default_runtime": "eager_int4_bf16_dequant",
        "default_mode": "fast",
        "supported_modes": ["fast", "order_invariant"],
        "source_lock": lock_receipt,
        **cal_meta,
        "bf16_resident_mb": bf16_mem["total_mb"],
        "int4_resident_mb": int4_mem["total_mb"],
        "resident_compression_ratio": round(
            bf16_mem["total_bytes"] / max(1, int4_mem["total_bytes"]), 3
        ),
    }
    save_quantized_scry_checkpoint(
        router.model,
        save_dir=dst,
        quant_meta=quant_meta,
        extra_manifest=manifest_extra,
    )
    shutil.copy2(Path(src_ckpt_dir) / "id_calibration.json", dst / "id_calibration.json")

    total_bytes = dir_size_bytes(dst)
    q_weights_bytes = int((dst / "quantized_backbone.safetensors").stat().st_size)
    manifest = {
        **manifest_extra,
        "weights_bytes": q_weights_bytes,
        "weights_mb": round(q_weights_bytes / (1024.0 * 1024.0), 3),
        "total_dir_bytes": total_bytes,
        "total_dir_mb": round(total_bytes / (1024.0 * 1024.0), 3),
        "quantized_backbone_sha256": sha256_file(dst / "quantized_backbone.safetensors"),
        "export_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    with open(dst / "sdk_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    del router
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest


def run_dev_int4_parity_gate(
    bf16_dir: str | Path,
    int4_dir: str | Path,
    out_dir: str | Path,
    device: str = "cuda",
    answerer_model_id: str = DEFAULT_PARITY_ANSWERER,
    answerer_batch_size: int = 16,
    max_drop_pp: float = 0.5,
    max_items: Optional[int] = None,
    skip_answerer: bool = False,
) -> Dict[str, Any]:
    parity_dir = Path(out_dir) / "dev_parity_2wiki"
    parity_dir.mkdir(parents=True, exist_ok=True)

    hp_titles = get_hotpotqa_train_titles(seed=42, n_items=20000)
    twiki_dev = load_2wiki_dev_500_1500(seed=42, target_k=20, hotpot_train_titles=hp_titles)
    assert_pool_stage2_locks(twiki_dev, context="stage3_pre_unseal_int4_dev_parity_2wiki")
    if max_items is not None:
        twiki_dev = twiki_dev[: int(max_items)]

    # Benchmark BF16 and reloaded mixed W4/W8 routers sequentially so peak VRAM reflects solo deployment.
    reg_a_payloads: Dict[str, Dict[str, Any]] = {}
    resident_mem: Dict[str, Dict[str, Any]] = {}

    for q_tag, sdk_path, q_arg in [
        ("bf16", bf16_dir, "none"),
        ("int4", int4_dir, "int4"),
    ]:
        router = ScryRouter.from_pretrained(
            sdk_path,
            quantization=q_arg,
            mode="fast",
            device=device,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        resident_mem[q_tag] = router.memory_footprint_mb()
        if torch.cuda.is_available() and str(device).startswith("cuda"):
            resident_mem[q_tag]["cuda_allocated_mb"] = round(
                torch.cuda.memory_allocated(torch.device(device)) / (1024.0 * 1024.0), 3
            )

        for mode_name, mode_tag in [("fast", "bs1"), ("order_invariant", "bs2")]:
            router.set_mode(mode_name)
            arm_key = f"{q_tag}_{mode_tag}"
            router.name = f"scry_0_8b_omni_{arm_key}"
            res = evaluate_regime_a(
                predictor=router,
                items=twiki_dev,
                save_path=parity_dir / f"2wiki_dev_{arm_key}.json",
                tau_sel=router.tau_sel,
            )
            reg_a_payloads[arm_key] = res

        del router
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ans_payloads: Dict[str, Dict[str, Any]] = {}
    if not skip_answerer:
        ans_dev = torch.device(device)
        ans_model, ans_tok = load_frozen_answerer(
            answerer_model_id, device=ans_dev, dtype=torch.bfloat16
        )
        questions = [str(it["question"]) for it in twiki_dev]
        aliases_list = [
            list(it.get("aliases") or ([it["answer"]] if it.get("answer") else []))
            for it in twiki_dev
        ]
        for arm_key in ("bf16_bs1", "int4_bs1", "bf16_bs2", "int4_bs2"):
            sels = [r["selected_dynamic"] for r in reg_a_payloads[arm_key]["items"]]
            sel_passages = [
                [str(it["candidates"][int(idx)]["formatted"]) for idx in sel]
                for it, sel in zip(twiki_dev, sels)
            ]
            ans_rows = evaluate_answerer_on_selections(
                model=ans_model,
                tok=ans_tok,
                model_id=answerer_model_id,
                questions=questions,
                aliases_list=aliases_list,
                selected_passages_list=sel_passages,
                device=ans_dev,
                batch_size=answerer_batch_size,
            )
            items_out = [
                {
                    "item_id": str(it["item_id"]),
                    "selected_indices": [int(x) for x in sel],
                    **row,
                }
                for it, sel, row in zip(twiki_dev, sels, ans_rows)
            ]
            n_ans = max(1, len(items_out))
            ans_summary = {
                "n": len(items_out),
                "em_pct": round(100.0 * sum(int(r["em_hit"]) for r in items_out) / n_ans, 3),
                "f1_pct": round(100.0 * sum(float(r["f1"]) for r in items_out) / n_ans, 3),
                "mean_prompt_toks": round(
                    sum(int(r["prompt_toks"]) for r in items_out) / n_ans, 2
                ),
                "mean_answerer_ms": round(
                    sum(float(r["answerer_ms"]) for r in items_out) / n_ans, 3
                ),
            }
            ares = {
                "arm": f"scry_0_8b_omni_{arm_key}",
                "dataset": "2wiki_dev",
                "answerer_model_id": answerer_model_id,
                "summary": ans_summary,
                "items": items_out,
            }
            with open(parity_dir / f"ans_4b_2wiki_dev_{arm_key}.json", "w", encoding="utf-8") as f:
                json.dump(ares, f, indent=2)
            ans_payloads[arm_key] = ares
        del ans_model, ans_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    mode_reports: Dict[str, Any] = {}
    all_passed = True
    for mode_tag in ("bs1", "bs2"):
        bf_rec = reg_a_payloads[f"bf16_{mode_tag}"]["items"]
        q4_rec = reg_a_payloads[f"int4_{mode_tag}"]["items"]
        bf_sum = reg_a_payloads[f"bf16_{mode_tag}"]["summary"]
        q4_sum = reg_a_payloads[f"int4_{mode_tag}"]["summary"]

        d_k_gold = round(
            float(q4_sum["chain_recall_k_gold_pct"]) - float(bf_sum["chain_recall_k_gold_pct"]), 3
        )
        d_dyn = round(
            float(q4_sum["chain_recall_dynamic_pct"]) - float(bf_sum["chain_recall_dynamic_pct"]), 3
        )
        tango_k_gold = paired_binary_noninferiority(
            [int(r["chain_hit_k_gold"]) for r in bf_rec],
            [int(r["chain_hit_k_gold"]) for r in q4_rec],
            margin_pp=max_drop_pp,
        )
        tango_dyn = paired_binary_noninferiority(
            [int(r["chain_hit_dynamic"]) for r in bf_rec],
            [int(r["chain_hit_dynamic"]) for r in q4_rec],
            margin_pp=max_drop_pp,
        )

        chain_k_gold_ok = (float(bf_sum["chain_recall_k_gold_pct"]) - float(q4_sum["chain_recall_k_gold_pct"])) <= max_drop_pp
        chain_dyn_ok = (float(bf_sum["chain_recall_dynamic_pct"]) - float(q4_sum["chain_recall_dynamic_pct"])) <= max_drop_pp

        entry: Dict[str, Any] = {
            "n": len(twiki_dev),
            "bf16_chain_k_gold_pct": float(bf_sum["chain_recall_k_gold_pct"]),
            "int4_chain_k_gold_pct": float(q4_sum["chain_recall_k_gold_pct"]),
            "delta_chain_k_gold_pp": d_k_gold,
            "chain_k_gold_within_0_5pp": bool(chain_k_gold_ok),
            "tango_chain_k_gold": tango_k_gold,
            "bf16_chain_dynamic_pct": float(bf_sum["chain_recall_dynamic_pct"]),
            "int4_chain_dynamic_pct": float(q4_sum["chain_recall_dynamic_pct"]),
            "delta_chain_dynamic_pp": d_dyn,
            "chain_dynamic_within_0_5pp": bool(chain_dyn_ok),
            "tango_chain_dynamic": tango_dyn,
        }

        em_ok = True
        if not skip_answerer:
            bf_ans_s = ans_payloads[f"bf16_{mode_tag}"]["summary"]
            q4_ans_s = ans_payloads[f"int4_{mode_tag}"]["summary"]
            bf_ans_it = ans_payloads[f"bf16_{mode_tag}"]["items"]
            q4_ans_it = ans_payloads[f"int4_{mode_tag}"]["items"]
            d_em = round(float(q4_ans_s["em_pct"]) - float(bf_ans_s["em_pct"]), 3)
            em_ok = (float(bf_ans_s["em_pct"]) - float(q4_ans_s["em_pct"])) <= max_drop_pp
            entry.update(
                {
                    "answerer_model_id": answerer_model_id,
                    "bf16_em_pct": float(bf_ans_s["em_pct"]),
                    "int4_em_pct": float(q4_ans_s["em_pct"]),
                    "delta_em_pp": d_em,
                    "em_within_0_5pp": bool(em_ok),
                    "tango_em": paired_binary_noninferiority(
                        [int(r["em_hit"]) for r in bf_ans_it],
                        [int(r["em_hit"]) for r in q4_ans_it],
                        margin_pp=max_drop_pp,
                    ),
                }
            )

        mode_pass = bool(chain_k_gold_ok and chain_dyn_ok and em_ok)
        entry["mode_gate_passed"] = mode_pass
        mode_reports[mode_tag] = entry
        if not mode_pass:
            all_passed = False

    report = {
        "endpoint_tier": "secondary_sdk_gate",
        "dataset": "2wiki_dev_500_1500",
        "n_items": len(twiki_dev),
        "max_allowed_drop_pp": float(max_drop_pp),
        "gate_passed": bool(all_passed),
        "resident_memory_mb": resident_mem,
        "modes": mode_reports,
    }
    gate_path = Path(out_dir) / "int4_dev_parity_gate.json"
    with open(gate_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Export locked Stage-2 Scry-0.8B-Omni to BF16 & packed INT4 SDKs + run pre-unseal dev parity gate."
    )
    p.add_argument("--checkpoint-dir", type=str, default=DEFAULT_LOCKED_STAGE2_CKPT)
    p.add_argument("--output-root", type=str, default=DEFAULT_SDK_OUT_ROOT)
    p.add_argument("--group-size", type=int, default=DEFAULT_INT4_GROUP_SIZE)
    p.add_argument(
        "--quant-preset",
        type=str,
        default=DEFAULT_QUANT_PRESET,
        choices=list(VALID_QUANT_PRESETS),
        help="Quantization preset (default: gptq_w4w8 ~516 MB: exact BF16 FullAttn q/k + GDN a/b, INT8 FullAttn v/o + GDN out_proj, ID-GPTQ INT4 MLPs + GDN qkv/z).",
    )
    p.add_argument("--gptq-cal-items", type=int, default=128)
    p.add_argument("--gptq-cal-seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--answerer-model", type=str, default=DEFAULT_PARITY_ANSWERER)
    p.add_argument("--answerer-batch-size", type=int, default=16)
    p.add_argument("--max-drop-pp", type=float, default=0.5)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--skip-parity-gate", action="store_true")
    p.add_argument("--skip-answerer", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    lock_receipt = verify_locked_stage2_checkpoint(args.checkpoint_dir)
    print(f"[LOCK VERIFIED] {lock_receipt['checkpoint_dir']}", flush=True)

    bf16_dir = out_root / "scry_0.8b_omni_bf16"
    int4_dir = out_root / "scry_0.8b_omni_int4"

    bf16_manifest = export_bf16_sdk_byte_exact(args.checkpoint_dir, bf16_dir, lock_receipt)
    int4_manifest = export_int4_sdk(
        args.checkpoint_dir,
        int4_dir,
        lock_receipt,
        group_size=args.group_size,
        quant_preset=args.quant_preset,
        gptq_cal_items=args.gptq_cal_items,
        gptq_cal_seed=args.gptq_cal_seed,
        device=args.device,
    )
    print(
        f"[EXPORTED] BF16={bf16_manifest['total_dir_mb']:.1f} MB | "
        f"INT4={int4_manifest['total_dir_mb']:.1f} MB "
        f"(resident {int4_manifest['int4_resident_mb']:.1f} MB, "
        f"{int4_manifest['resident_compression_ratio']:.2f}x smaller)",
        flush=True,
    )

    summary: Dict[str, Any] = {
        "endpoint_tier": "secondary_sdk_gate",
        "source_lock": lock_receipt,
        "bf16_export": bf16_manifest,
        "int4_export": int4_manifest,
    }

    if not args.skip_parity_gate:
        parity = run_dev_int4_parity_gate(
            bf16_dir=bf16_dir,
            int4_dir=int4_dir,
            out_dir=out_root,
            device=args.device,
            answerer_model_id=args.answerer_model,
            answerer_batch_size=args.answerer_batch_size,
            max_drop_pp=args.max_drop_pp,
            max_items=args.max_items,
            skip_answerer=args.skip_answerer,
        )
        summary["dev_parity_gate"] = parity
        with open(out_root / "export_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        print(json.dumps(summary, indent=2), flush=True)
        if not parity["gate_passed"]:
            print("[FAIL] INT4 dev parity gate exceeded <= 0.5 pp drop threshold!", flush=True)
            return 2
        return 0

    with open(out_root / "export_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
