#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch

from scry.frozen_study.config import get_results_dir
from scry.frozen_study.prefill.cache import get_chat_parts
from scry.frozen_study.prefill.datasets import load_dataset_cell
from scry.frozen_study.prefill.gdn import (
    compute_gdn_exact_q_to_p_weights,
    extract_gdn_qkvgb_from_module,
    pure_fp32_forward_gdn,
)
from scry.frozen_study.prefill.hooks import get_qwen35_layers, load_model_and_tokenizer
from scry.frozen_study.retrieval.prompts import FEWSHOT_D2B


@torch.inference_mode()
def run_gate0_for_model(model_tag: str, prompts: List[str], device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    model, tok, model_id = load_model_and_tokenizer(model_tag, device=device)
    _, gdn_layers = get_qwen35_layers(model)
    user_hdr, _, _ = get_chat_parts(tok, model_id)

    per_prompt_max_err_bf16: List[float] = []
    per_prompt_max_err_fp32: List[float] = []
    per_layer_max_err_bf16: Dict[int, float] = {l_idx: 0.0 for l_idx, _ in gdn_layers}
    per_layer_max_err_fp32: Dict[int, float] = {l_idx: 0.0 for l_idx, _ in gdn_layers}

    for pi, raw_p in enumerate(prompts):
        full_str = f"{user_hdr}{raw_p}"
        ids = tok.encode(full_str, add_special_tokens=False)
        q_pos = len(ids) - 1

        captured_in: Dict[int, torch.Tensor] = {}
        captured_core_out: Dict[int, torch.Tensor] = {}
        orig_fwds: Dict[int, Any] = {}
        orig_norms: Dict[int, Any] = {}

        def _make_gdn_hook(l_idx: int, orig_fn: Any):
            def _w(self_mod, hidden_states, *args, **kwargs):
                captured_in[l_idx] = hidden_states.detach()
                return orig_fn(hidden_states, *args, **kwargs)
            return _w

        def _make_norm_hook(l_idx: int, orig_fn: Any):
            def _w(self_norm, core_attn_out, z, *args, **kwargs):
                captured_core_out[l_idx] = core_attn_out.detach()
                return orig_fn(core_attn_out, z, *args, **kwargs)
            return _w

        for l_idx, mod in gdn_layers:
            orig_fwds[l_idx] = mod.forward
            orig_norms[l_idx] = mod.norm.forward
            mod.forward = types.MethodType(_make_gdn_hook(l_idx, orig_fwds[l_idx]), mod)
            mod.norm.forward = types.MethodType(_make_norm_hook(l_idx, orig_norms[l_idx]), mod.norm)

        try:
            _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
        finally:
            for l_idx, mod in gdn_layers:
                mod.forward = orig_fwds[l_idx]
                mod.norm.forward = orig_norms[l_idx]

        p_max_bf16 = 0.0
        p_max_fp32 = 0.0
        for l_idx, mod in gdn_layers:
            h_in = captured_in[l_idx]
            q_s, k_s, v_s, g_s, b_s = extract_gdn_qkvgb_from_module(mod, h_in)
            c_all, _ = compute_gdn_exact_q_to_p_weights(q_s, k_s, v_s, g_s, b_s, q_positions=[q_pos])
            c_vec = c_all[:, 0, :]
            recon = torch.einsum("hl,lhd->hd", c_vec, v_s.float())

            out_fp32_ref = pure_fp32_forward_gdn(q_s, k_s, v_s, g_s, b_s)
            actual_fp32 = out_fp32_ref[q_pos].float()
            rel_err_fp32 = float((recon - actual_fp32).norm() / actual_fp32.norm().clamp(min=1e-8))
            p_max_fp32 = max(p_max_fp32, rel_err_fp32)
            per_layer_max_err_fp32[l_idx] = max(per_layer_max_err_fp32[l_idx], rel_err_fp32)

            core = captured_core_out[l_idx]
            if core.ndim == 4:
                actual = core[0, q_pos].float()
            elif core.ndim == 3:
                actual = core[q_pos].float()
            elif core.ndim == 2:
                actual = core.reshape(len(ids), -1, core.shape[-1])[q_pos].float()
            else:
                raise RuntimeError(f"Unexpected core_attn_out shape: {tuple(core.shape)}")

            rel_err_bf16 = float((recon - actual).norm() / actual.norm().clamp(min=1e-8))
            p_max_bf16 = max(p_max_bf16, rel_err_bf16)
            per_layer_max_err_bf16[l_idx] = max(per_layer_max_err_bf16[l_idx], rel_err_bf16)

        per_prompt_max_err_fp32.append(round(p_max_fp32, 7))
        per_prompt_max_err_bf16.append(round(p_max_bf16, 6))
        print(
            f"  [GATE 0 {model_tag}] prompt {pi + 1}/{len(prompts)} (L={len(ids)}) "
            f"fp32_ref_err={p_max_fp32:.7f} | bf16_kernel_err={p_max_bf16:.6f}",
            flush=True,
        )

    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    overall_fp32 = max(per_layer_max_err_fp32.values())
    overall_bf16 = max(per_layer_max_err_bf16.values())
    passed = bool(overall_fp32 < 0.001 and overall_bf16 < 0.01)
    print(
        f"[GATE 0 {model_tag}] n_gdn_layers={len(gdn_layers)} | fp32_max={overall_fp32:.7f} | "
        f"bf16_max={overall_bf16:.6f} | PASS={passed} ({time.time() - t0:.1f}s)",
        flush=True,
    )
    return {
        "model_tag": model_tag,
        "n_gdn_layers": len(gdn_layers),
        "n_prompts": len(prompts),
        "per_prompt_max_rel_err_fp32_ref": per_prompt_max_err_fp32,
        "per_prompt_max_rel_err_bf16_kernel": per_prompt_max_err_bf16,
        "overall_max_rel_err_fp32_ref": round(overall_fp32, 7),
        "overall_max_rel_err_bf16_kernel": round(overall_bf16, 6),
        "passed_0.001": passed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 0 GDN Backward Scattering Adjoint Exactness Audit")
    ap.add_argument("--models", nargs="+", default=["qwen35_0.8b", "qwen35_4b"])
    ap.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device(args.device)
    cell = load_dataset_cell("2wiki")
    prompts = []
    for i in range(5):
        q = cell["meta"][i]["question"]
        j0, j1 = cell["p1_all"][i]
        prompts.append(f"{FEWSHOT_D2B}Reference passages:\n[1] {cell['bp'][j0]}\n[2] {cell['bp'][j1]}\n\nQuestion: {q}")

    out: Dict[str, Any] = {
        "experiment": "Gate0_GDN_Backward_Adjoint_Exactness_Test",
        "threshold_rel_err": 0.001,
        "models": {},
    }
    for mtag in args.models:
        out["models"][mtag] = run_gate0_for_model(mtag, prompts, device)
    out["all_passed"] = all(v["passed_0.001"] for v in out["models"].values())
    p_out = args.out or (get_results_dir("phase2") / "gate0_gdn_exactness.json")
    p_out.parent.mkdir(parents=True, exist_ok=True)
    p_out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[GATE 0 SAVED] {p_out} | ALL_PASSED={out['all_passed']}", flush=True)
    if not out["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
