from __future__ import annotations

import argparse
import gc
import gzip
import json
import pickle
import time
import types
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from scry.frozen_study.retrieval.prompts import FEWSHOT_D2B
from scry.frozen_study.prefill.cache import greedy_decode_bs1_cached as _greedy_decode_bare_lm
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts, get_stop_ids as _get_stop_ids
from scry.frozen_study.experiments.common import (
    CACHE_P2,
    QWEN35_MODELS,
    ensure_dirs,
    get_qwen35_layers,
    load_dataset_cell,
    load_qwen35_model,
)
from scry.frozen_study.experiments.common import resolve_repobench_gz
from scry.frozen_study.experiments.phase2.exp_batch3_generators_c2_e3_f5_e2 import _encode_bge_m3
from scry.frozen_study.experiments.phase3.exp_p3_second_read_pushed import _build_b2_branch_prompt, _get_ada8_topL_cands, _load_size_head_model

from scry.frozen_study.config import get_results_dir as _get_results_dir
RESULTS_P3 = _get_results_dir("phase3")


def _stats_ms(arr: List[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "n": int(len(a)),
        "mean_ms": round(float(a.mean()), 2),
        "median_ms": round(float(np.median(a)), 2),
        "p90_ms": round(float(np.percentile(a, 90)), 2),
    }


@torch.inference_mode()
def run_solo_timing(device: torch.device, n_warm: int = 10, n_timed: int = 50) -> Dict[str, Any]:
    t0 = time.time()
    n_tot = n_warm + n_timed
    cell = load_dataset_cell("2wiki")
    meta, bp, p1_all = cell["meta"][:n_tot], cell["bp"], cell["p1_all"][:n_tot]
    hm_4b = _load_size_head_model("qwen35_4b")
    cands20_4b, _, _ = _get_ada8_topL_cands("qwen35_4b", "2wiki", cell, hm_4b, n=n_tot, L=20)

    print("[TIMING] 1/3 BGE-M3 bs=1 live rerank (d=10 & d=20)...", flush=True)
    from transformers import AutoModel, AutoTokenizer
    from scry.frozen_study.config import is_offline_mode, resolve_model_id
    bge_id = resolve_model_id("bge_m3")
    bge_tok = AutoTokenizer.from_pretrained(bge_id, local_files_only=is_offline_mode())
    bge_mod = AutoModel.from_pretrained(bge_id, local_files_only=is_offline_mode(), dtype=torch.bfloat16).to(device).eval()

    bge_ms = {"d10": [], "d20": []}
    for dep in (10, 20):
        for i in range(n_tot):
            q = str(meta[i]["question"])
            txts = [q] + [" ".join(bp[c].split()[:52]) for c in cands20_4b[i][:dep]]
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            enc = bge_tok(txts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            emb = bge_mod(**enc).last_hidden_state[:, 0]
            emb = F.normalize(emb.float(), dim=-1)
            _ = emb[1:] @ emb[0]
            torch.cuda.synchronize(device)
            if i >= n_warm:
                bge_ms[f"d{dep}"].append(1000.0 * (time.perf_counter() - ts))
    del bge_mod, bge_tok
    gc.collect()
    torch.cuda.empty_cache()

    gz_path = resolve_repobench_gz()
    with gzip.open(gz_path, "rb") as f:
        rb = pickle.load(f)
    tok_ref = AutoTokenizer.from_pretrained(resolve_model_id("qwen35_4b"), local_files_only=is_offline_mode())
    rb_codes: List[str] = []
    for ex in rb["test"]["easy"]:
        cf = (str(ex.get("import_statement", "")) + "\n" + str(ex.get("code", ""))).lstrip("\n")
        if cf and not cf.endswith("\n"):
            cf += "\n"
        if len(tok_ref.encode(cf, add_special_tokens=False)) >= 24:
            rb_codes.append(cf)
            if len(rb_codes) >= n_tot:
                break

    by_size: Dict[str, Any] = {}
    for mtag in ("qwen35_0.8b", "qwen35_2b", "qwen35_4b"):
        print(f"[TIMING] 2/3 {mtag} solo timings (B2 d10/d20, E2 read/gen, D2)...", flush=True)
        model, tok, model_id = load_qwen35_model(mtag, device)
        full_layers, _ = get_qwen35_layers(model)
        user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
        stop_ids = _get_stop_ids(tok)

        def _run_prefill_with_read_hook(ids: List[int], qs_r: int, qe_r: int, p_idx_t: torch.Tensor) -> float:
            cap = {}
            orig_f = {}
            def _mw(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                    _, ql, _ = hidden_states.shape
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd * 2), 2, dim=-1)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    k_s = self_attn.k_norm(self_attn.k_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd)).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                    k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(qs_r, qe_r, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(ql, device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                    return out_f
                return _w
            torch.cuda.synchronize(device)
            ts = time.perf_counter()
            for l_idx, mod in full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
            _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_f[l_idx]
            torch.cuda.synchronize(device)
            return 1000.0 * (time.perf_counter() - ts)

        b2_d10_ms, b2_d20_ms, d2_ms = [], [], []
        for i in range(n_tot):
            q = str(meta[i]["question"])
            pids = p1_all[i]
            for dep, dst in ((10, b2_d10_ms), (20, b2_d20_ms)):
                full_s, _, q_cs = _build_b2_branch_prompt(user_hdr, [bp[pids[0]], bp[pids[1]]], [bp[c] for c in cands20_4b[i][:dep]], q, snip_words=52)
                ids = tok.encode(full_s, add_special_tokens=False)
                qs_r = max(1, len(ids) - 16)
                p_idx_t = torch.arange(0, qs_r, dtype=torch.long, device=device)
                ms = _run_prefill_with_read_hook(ids, qs_r, len(ids), p_idx_t)
                if i >= n_warm:
                    dst.append(ms)
            p4_s = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] {bp[pids[0]]}\n[2] {bp[pids[1]]}\n[3] {bp[cands20_4b[i][0]]}\n[4] {bp[cands20_4b[i][1]]}\n\nQuestion: {q}"
            ids4 = tok.encode(p4_s, add_special_tokens=False)
            qs4 = max(1, len(ids4) - 16)
            ms4 = _run_prefill_with_read_hook(ids4, qs4, len(ids4), torch.arange(0, qs4, dtype=torch.long, device=device))
            if i >= n_warm:
                d2_ms.append(ms4)

        e2_read_ms, e2_gen_ms, e2_gen_toks = [], [], []
        for i in range(n_tot):
            ids = tok.encode(rb_codes[i], add_special_tokens=False)[-1024:]
            qs = max(1, len(ids) - 16)
            ms_r = _run_prefill_with_read_hook(ids, qs, len(ids), torch.arange(0, qs, dtype=torch.long, device=device))
            torch.cuda.synchronize(device)
            tg0 = time.perf_counter()
            out_p = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1, return_dict=True)
            cache = getattr(out_p, "cache", None) or out_p.past_key_values
            cur_logits = out_p.logits[0, -1]
            cur_pos = len(ids)
            gen_ids = []
            seen_non_ws = False
            for _ in range(24):
                nid = int(cur_logits.argmax().item())
                if nid in stop_ids:
                    break
                piece = tok.decode([nid], skip_special_tokens=True)
                if seen_non_ws and "\n" in piece:
                    break
                if piece.strip():
                    seen_non_ws = True
                gen_ids.append(nid)
                out_s = model(
                    input_ids=torch.tensor([[nid]], dtype=torch.long, device=device),
                    cache=cache,
                    cache_position=torch.tensor([cur_pos], dtype=torch.long, device=device),
                    use_cache=True,
                    logits_to_keep=1,
                    return_dict=True,
                )
                cur_pos += 1
                cur_logits = out_s.logits[0, -1]
            torch.cuda.synchronize(device)
            ms_g = 1000.0 * (time.perf_counter() - tg0)
            if i >= n_warm:
                e2_read_ms.append(ms_r)
                e2_gen_ms.append(ms_g)
                e2_gen_toks.append(len(gen_ids))

        by_size[mtag] = {
            "b2_d10_branch": _stats_ms(b2_d10_ms),
            "b2_d20_branch": _stats_ms(b2_d20_ms),
            "d2_4pass_branch": _stats_ms(d2_ms),
            "e2_read": _stats_ms(e2_read_ms),
            "e2_gen_24tok_line": {**_stats_ms(e2_gen_ms), "mean_gen_toks": round(float(np.mean(e2_gen_toks)), 1)},
            "e2_speedup_x": round(float(np.mean(e2_gen_ms)) / max(1e-6, float(np.mean(e2_read_ms))), 2),
        }
        print(f"  [SOLO {mtag:11s}] B2_d10={by_size[mtag]['b2_d10_branch']['median_ms']}ms | B2_d20={by_size[mtag]['b2_d20_branch']['median_ms']}ms | "
              f"D2={by_size[mtag]['d2_4pass_branch']['median_ms']}ms | E2 read={by_size[mtag]['e2_read']['median_ms']}ms vs gen={by_size[mtag]['e2_gen_24tok_line']['median_ms']}ms ({by_size[mtag]['e2_gen_24tok_line']['mean_gen_toks']} tok, {by_size[mtag]['e2_speedup_x']}x)", flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = {
        "experiment": "P3_Solo_Idle_GPU_Latency_Microbenchmark",
        "device": str(device),
        "n_warmup": n_warm,
        "n_timed": n_timed,
        "bge_m3_bs1_live": {k: _stats_ms(v) for k, v in bge_ms.items()},
        "by_size": by_size,
        "elapsed_s": round(time.time() - t0, 1),
    }
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_solo_timing.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 Solo Idle-GPU Latency Microbenchmark")
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    ensure_dirs()
    run_solo_timing(torch.device(args.device))


if __name__ == "__main__":
    main()
