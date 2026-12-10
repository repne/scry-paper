from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
import types
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from scry.frozen_study.config import load_hf_dataset as _load_hf_offline
from scry.frozen_study.retrieval.prompts import FEWSHOT_D2B, build_qa_prompt, compute_em_and_f1
from scry.frozen_study.retrieval.bm25 import bm25_tokenize as _bm25_tok
from scry.frozen_study.prefill.probes import apply_head_logistic_np, fit_head_logistic
from scry.frozen_study.retrieval.adasparse import extract_adasparse_kept as _extract_adasparse_kept, terms_from_kept as _terms_from_kept
from scry.frozen_study.retrieval.bm25 import STOPWORDS
from scry.frozen_study.retrieval.bm25 import FastSparseBM25
from scry.frozen_study.retrieval.bm25 import build_weighted_added_bm25_terms
from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi
from scry.frozen_study.retrieval.prompts import score_arm_multi
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts
from scry.frozen_study.experiments.common import (
    ALL_QWEN35_TAGS,
    CACHE_P2,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    apply_head_model_any,
    batched_greedy_decode_with_margin,
    compute_auroc,
    ensure_dirs,
    get_qwen35_layers,
    load_dataset_cell,
    load_qwen35_model,
)
from scry.frozen_study.experiments.phase2.exp_batch2_d2_e1_e4 import (
    _extract_issue_identifiers,
    _extract_patch_symbols,
    _score_yes_no_logit_diff,
)
from scry.frozen_study.experiments.phase2.exp_batch3_generators_c2_e3_f5_e2 import (
    _generate_c2_items,
    _generate_e3_items,
)
from scry.frozen_study.experiments.phase2.exp_cpu_suite import _cv_l2_ridge_oof
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority

from scry.frozen_study.config import get_results_dir as _get_results_dir
RESULTS_P3 = _get_results_dir("phase3")


def _load_size_head_model(model_tag: str) -> Dict[str, Any]:
    from scry.frozen_study.config import resolve_weight_path
    p = resolve_weight_path(model_tag, verify_sha256=(model_tag == "qwen35_4b"))
    return torch.load(p, map_location="cpu", weights_only=False)


_D2_YN_2SHOT_PREFIX = (
    "Example 1:\n"
    "Reference passages:\n"
    "[1] Valletta: Valletta is the capital city of Malta, located on the southeastern coast of the main island.\n"
    "[2] Malta: Malta is an island country in Southern Europe whose official languages are Maltese and English.\n\n"
    "Question: What are the official languages of the country whose capital is Valletta?\n"
    "Can this question be completely answered from the two passages above? Reply only Yes or No.\n"
    "Answer: Yes\n\n"
    "Example 2:\n"
    "Reference passages:\n"
    "[1] Danube: The Danube is Europe's second-longest river, flowing through ten countries from Germany to the Black Sea.\n"
    "[2] Rhine: The Rhine is a major European river that originates in the Swiss Alps and flows north into the North Sea.\n\n"
    "Question: Who designed the oldest suspension bridge crossing the Danube in Budapest?\n"
    "Can this question be completely answered from the two passages above? Reply only Yes or No.\n"
    "Answer: No\n\n"
)


@torch.inference_mode()
def _score_yes_no_with_mass(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    model_id: str,
    device: torch.device,
    batch_size: int = 24,
) -> Tuple[np.ndarray, float]:
    user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
    yes_ids = sorted({tok.encode(s, add_special_tokens=False)[-1] for s in ("Yes", "yes", " Yes")})
    no_ids = sorted({tok.encode(s, add_special_tokens=False)[-1] for s in ("No", "no", " No")})
    old_pad = tok.padding_side
    tok.padding_side = "left"
    scores: List[float] = []
    yn_masses: List[float] = []
    for s in range(0, len(prompts), batch_size):
        chunk = [f"{user_hdr}{p}{asst_hdr}" for p in prompts[s : s + batch_size]]
        enc = tok(chunk, padding=True, return_tensors="pt", add_special_tokens=False).to(device)
        logits = model(**enc, use_cache=False, logits_to_keep=1, return_dict=True).logits[:, -1, :].float()
        probs = F.softmax(logits, dim=-1)
        yn_masses.extend((probs[:, yes_ids].sum(dim=-1) + probs[:, no_ids].sum(dim=-1)).cpu().tolist())
        y_lse = torch.logsumexp(logits[:, yes_ids], dim=-1)
        n_lse = torch.logsumexp(logits[:, no_ids], dim=-1)
        scores.extend((y_lse - n_lse).cpu().tolist())
    tok.padding_side = old_pad
    return np.array(scores, dtype=np.float64), round(float(np.mean(yn_masses)), 4)


def run_d2_4sizes(device: torch.device, sizes: Sequence[str] = ALL_QWEN35_TAGS) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    n = 400
    meta, bp, bm25 = cell["meta"][:n], cell["bp"], cell["bm25"]

    rng_slot = np.random.default_rng(2026)
    items: List[Dict[str, Any]] = []
    for i in range(n):
        q = str(meta[i]["question"])
        aliases = meta[i].get("aliases") or [meta[i]["answer"]]
        q_toks = {t for t in _bm25_tok(q) if t not in STOPWORDS}
        g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
        d2 = bm25.search_text_topk(q, k=2, exclude=[g1, g2])
        triples = [
            (2, bp[g1], bp[g2]),
            (1, bp[g1], bp[d2[0]]),
            (0, bp[d2[0]], bp[d2[1]]),
        ]
        for lbl, pa_raw, pb_raw in triples:
            p1_txt, p2_txt = (pa_raw, pb_raw) if rng_slot.random() < 0.5 else (pb_raw, pa_raw)
            p_toks = set(_bm25_tok(p1_txt)) | set(_bm25_tok(p2_txt))
            ov = len(q_toks & p_toks) / max(1, len(q_toks))
            ov_p1 = len(q_toks & set(_bm25_tok(p1_txt))) / max(1, len(q_toks))
            ov_p2 = len(q_toks & set(_bm25_tok(p2_txt))) / max(1, len(q_toks))
            items.append({
                "q": q,
                "aliases": aliases,
                "label": lbl,
                "group": i,
                "p1_txt": p1_txt,
                "p2_txt": p2_txt,
                "ov_feat": np.array([ov, min(ov_p1, ov_p2), max(ov_p1, ov_p2)], dtype=np.float32),
                "yn_prompt": (
                    f"Reference passages:\n[1] {p1_txt}\n[2] {p2_txt}\n\nQuestion: {q}\n"
                    "Can this question be completely answered from the two passages above? Reply only Yes or No."
                ),
                "yn_2shot_prompt": (
                    f"{_D2_YN_2SHOT_PREFIX}"
                    f"Reference passages:\n[1] {p1_txt}\n[2] {p2_txt}\n\nQuestion: {q}\n"
                    "Can this question be completely answered from the two passages above? Reply only Yes or No.\nAnswer:"
                ),
                "qa_prompt": build_qa_prompt("D2b", q, [p1_txt, p2_txt]),
            })

    y_arr = np.array([it["label"] for it in items], dtype=np.int64)
    g_arr = np.array([it["group"] for it in items], dtype=np.int64)
    X_ov = np.vstack([it["ov_feat"] for it in items])
    yn_prompts = [it["yn_prompt"] for it in items]
    yn_2shot_prompts = [it["yn_2shot_prompt"] for it in items]
    qa_prompts = [it["qa_prompt"] for it in items]

    def _em_vs_cov(scores: np.ndarray, ems: np.ndarray) -> Dict[str, float]:
        ord_s = np.argsort(scores)[::-1]
        out_c = {}
        for cov in (0.2, 0.4, 0.6, 0.8, 1.0):
            k = max(1, int(round(cov * len(scores))))
            out_c[f"cov_{int(100*cov)}pct"] = round(100.0 * float(ems[ord_s[:k]].mean()), 2)
        return out_c

    by_size: Dict[str, Any] = {}
    for mtag in sizes:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(mtag, device)
        full_layers, _ = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        user_hdr, _, _ = _get_chat_parts(tok, model_id)

        feats_scalar_mass: List[float] = []
        feats_mass: List[np.ndarray] = []
        feats_qside: List[np.ndarray] = []
        feats_resid: List[np.ndarray] = []

        with torch.inference_mode():
            for it in items:
                pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] "
                mid = "\n[2] "
                full_s = pre + it["p1_txt"] + mid + it["p2_txt"] + f"\n\nQuestion: {it['q']}"
                p1_cs, p1_ce = len(pre), len(pre) + len(it["p1_txt"])
                p2_cs, p2_ce = p1_ce + len(mid), p1_ce + len(mid) + len(it["p2_txt"])
                q_cs = p2_ce + len("\n\nQuestion: ")
                enc = tok(full_s, add_special_tokens=False, return_offsets_mapping=True)
                ids, offs = enc["input_ids"], enc["offset_mapping"]
                p_tidx, q_tidx = [], []
                for ti, (cs, ce) in enumerate(offs):
                    if ce <= cs:
                        continue
                    if (ce > p1_cs and cs < p1_ce) or (ce > p2_cs and cs < p2_ce):
                        p_tidx.append(ti)
                    elif ce > q_cs:
                        q_tidx.append(ti)
                if not q_tidx:
                    q_tidx = [len(ids) - 1]
                rs, re_ = q_tidx[0], q_tidx[-1] + 1
                p_idx_t = torch.tensor(p_tidx, dtype=torch.long, device=device)

                cap_m: Dict[int, torch.Tensor] = {}
                orig_f = {}

                def _mw(l_idx: int, orig_fn: Any):
                    def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                        out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                        _, q_len, _ = hidden_states.shape
                        hd = self_attn.head_dim
                        q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd * 2), 2, dim=-1)
                        q_s = self_attn.q_norm(q_s).transpose(1, 2)
                        k_s = self_attn.k_norm(self_attn.k_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                        k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                        logits = (torch.matmul(q_s[0, :, rs:re_, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                        q_abs = torch.arange(rs, re_, device=logits.device).unsqueeze(1)
                        k_abs = torch.arange(q_len, device=logits.device).unsqueeze(0)
                        logits = logits.masked_fill(k_abs > q_abs, -1e9)
                        cap_m[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].sum(dim=-1).detach().cpu()
                        return out_f
                    return _w

                for l_idx, mod in full_layers:
                    orig_f[l_idx] = mod.forward
                    mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
                out_m = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
                for l_idx, mod in full_layers:
                    mod.forward = orig_f[l_idx]

                q_mass = torch.cat([cap_m[l] for l in full_indices], dim=0).float()
                feats_scalar_mass.append(float(q_mass.mean().item()))
                feats_mass.append(q_mass.mean(dim=-1).numpy())
                feats_qside.append(np.concatenate([q_mass.min(dim=-1).values.numpy(), q_mass.std(dim=-1, unbiased=False).numpy()]))
                feats_resid.append(out_m.last_hidden_state[0, -1].detach().float().cpu().numpy())

            bs = 32 if mtag in ("qwen35_0.8b", "qwen35_2b") else 24
            yn_scores, yn0_mass = _score_yes_no_with_mass(model, tok, yn_prompts, model_id, device, batch_size=bs)
            yn2_scores, yn2_mass = _score_yes_no_with_mass(model, tok, yn_2shot_prompts, model_id, device, batch_size=bs)
            qa_preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=bs, max_new_tokens=20)
            qa_em_arr = np.array([int(compute_em_and_f1(p, it["aliases"])[0]) for p, it in zip(qa_preds, items)], dtype=np.float64)

        del model
        gc.collect()
        torch.cuda.empty_cache()

        s_mass = np.array(feats_scalar_mass, dtype=np.float64)
        X_m = np.vstack(feats_mass)
        X_q = np.vstack(feats_qside)
        X_r = np.vstack(feats_resid)
        X_all = np.hstack([X_m, X_q, X_r])

        tasks_mask = {
            "nothing_0_vs_both_2": (y_arr != 1),
            "hop2_missing_1_vs_both_2": (y_arr != 0),
        }
        t_res: Dict[str, Any] = {}
        for tname, mask in tasks_mask.items():
            yb = (y_arr[mask] == 2).astype(np.int64)
            gb = g_arr[mask]
            em_sub = qa_em_arr[mask]
            oof_ov, auc_ov = _cv_l2_ridge_oof(X_ov[mask], yb, n_folds=5, groups=gb)
            oof_m, auc_m = _cv_l2_ridge_oof(X_m[mask], yb, n_folds=5, groups=gb)
            oof_q, auc_q = _cv_l2_ridge_oof(X_q[mask], yb, n_folds=5, groups=gb)
            oof_r, auc_r = _cv_l2_ridge_oof(X_r[mask], yb, n_folds=5, groups=gb)
            oof_all, auc_all = _cv_l2_ridge_oof(X_all[mask], yb, n_folds=5, groups=gb)
            auc_scalar = compute_auroc(yb, s_mass[mask])
            auc_dec = compute_auroc(yb, yn_scores[mask])
            auc_dec2 = compute_auroc(yb, yn2_scores[mask])
            aucs = {
                "word_overlap_nomodel": auc_ov,
                "decoded_yes_no_0shot": auc_dec,
                "decoded_yes_no_2shot": auc_dec2,
                "zero_param_scalar_mass": auc_scalar,
                "per_head_mass_ridge": auc_m,
                "qside_read_ridge": auc_q,
                "last_q_resid_ridge": auc_r,
                "combined_prefill_probe": auc_all,
            }
            cov_curves = {
                "word_overlap_nomodel": _em_vs_cov(oof_ov, em_sub),
                "decoded_yes_no_0shot": _em_vs_cov(yn_scores[mask], em_sub),
                "decoded_yes_no_2shot": _em_vs_cov(yn2_scores[mask], em_sub),
                "zero_param_scalar_mass": _em_vs_cov(s_mass[mask], em_sub),
                "per_head_mass_ridge": _em_vs_cov(oof_m, em_sub),
                "combined_prefill_probe": _em_vs_cov(oof_all, em_sub),
            }
            t_res[tname] = {"n_pairs": int(mask.sum()), "auroc": aucs, "em_vs_coverage": cov_curves}

        em_ctx = {
            "both_gold_2": round(100.0 * float(qa_em_arr[y_arr == 2].mean()), 2),
            "hop2_missing_1": round(100.0 * float(qa_em_arr[y_arr == 1].mean()), 2),
            "nothing_0": round(100.0 * float(qa_em_arr[y_arr == 0].mean()), 2),
        }
        by_size[mtag] = {
            "em_by_context_type_pct": em_ctx,
            "yn_format_prob_mass": {"0shot": yn0_mass, "2shot": yn2_mass},
            "tasks": t_res,
            "elapsed_s": round(time.time() - ts, 1),
        }
        h2 = t_res["hop2_missing_1_vs_both_2"]["auroc"]
        n0 = t_res["nothing_0_vs_both_2"]["auroc"]
        print(
            f"[D2 {mtag:11s}] ({by_size[mtag]['elapsed_s']}s) yn_mass(0s/2s)={yn0_mass:.2f}/{yn2_mass:.2f} | "
            f"Nothing: scalar={n0['zero_param_scalar_mass']:.3f} head_r={n0['per_head_mass_ridge']:.3f} dec0={n0['decoded_yes_no_0shot']:.3f} dec2={n0['decoded_yes_no_2shot']:.3f} | "
            f"Hop2Miss: scalar={h2['zero_param_scalar_mass']:.3f} head_r={h2['per_head_mass_ridge']:.3f} comb={h2['combined_prefill_probe']:.3f} dec0={h2['decoded_yes_no_0shot']:.3f} dec2={h2['decoded_yes_no_2shot']:.3f}",
            flush=True,
        )

    out = {"experiment": "P3_D2_Sufficiency_4Sizes", "n_questions": n, "by_size": by_size, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_d2_4sizes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_e1_4sizes(device: torch.device, sizes: Sequence[str] = ALL_QWEN35_TAGS) -> Dict[str, Any]:
    t0 = time.time()
    rows_map: Dict[str, Dict[str, Any]] = {}
    for dname in ("princeton-nlp/SWE-bench_Lite", "princeton-nlp/SWE-bench_Verified"):
        try:
            ds = _load_hf_offline(dname)
            split_k = "test" if "test" in ds else list(ds.keys())[0]
            for ex in ds[split_k]:
                iid = str(ex["instance_id"])
                if iid not in rows_map:
                    rows_map[iid] = {
                        "id": iid,
                        "issue": str(ex["problem_statement"])[:3500],
                        "gold_syms": _extract_patch_symbols(str(ex["patch"])),
                    }
        except Exception as e:
            print(f"[E1 WARN] {dname}: {e}", flush=True)

    rows = [r for r in rows_map.values() if r["gold_syms"] and len(r["issue"]) > 30]
    n = len(rows)
    df_cnt_all: Counter = Counter()
    df_cnt_tr: Counter = Counter()
    issue_id_lists: List[List[Tuple[str, int, int]]] = []
    in_issue_flags: List[int] = []
    for idx_r, r in enumerate(rows):
        id_l = _extract_issue_identifiers(r["issue"])
        issue_id_lists.append(id_l)
        u_syms = {w for w, _, _ in id_l}
        for w in u_syms:
            df_cnt_all[w] += 1
            if idx_r < 400:
                df_cnt_tr[w] += 1
        in_issue_flags.append(int(bool(u_syms & r["gold_syms"])))
    ceiling_pct = round(100.0 * float(np.mean(in_issue_flags)), 2)
    print(f"[E1 4-SIZES] Loaded N={n} unique SWE-bench issues | ceiling={ceiling_pct:.2f}%", flush=True)

    by_size: Dict[str, Any] = {}
    for mtag in sizes:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(mtag, device)
        hm_wiki = _load_size_head_model(mtag)
        full_layers, _ = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        user_hdr, _, _ = _get_chat_parts(tok, model_id)

        raw_h_all: List[torch.Tensor] = []
        csl_all: List[List[Tuple[int, int]]] = []
        with torch.inference_mode():
            for r in rows:
                pre = f"{user_hdr}GitHub Issue:\n"
                iss = r["issue"]
                full_s = pre + iss + "\n\nWhich function or file must change?"
                p_cs, p_ce = len(pre), len(pre) + len(iss)
                q_cs = p_ce + len("\n\n")
                enc = tok(full_s, add_special_tokens=False, return_offsets_mapping=True)
                ids, offs = enc["input_ids"], enc["offset_mapping"]
                p_tidx, p_csl, q_tidx = [], [], []
                for ti, (cs, ce) in enumerate(offs):
                    if ce <= cs:
                        continue
                    if ce > p_cs and cs < p_ce:
                        p_tidx.append(ti)
                        p_csl.append((max(0, cs - p_cs), min(len(iss), ce - p_cs)))
                    elif ce > q_cs:
                        q_tidx.append(ti)
                if not q_tidx:
                    q_tidx = [len(ids) - 1]
                rs, re_ = q_tidx[0], q_tidx[-1] + 1
                p_idx_t = torch.tensor(p_tidx, dtype=torch.long, device=device)

                cap: Dict[int, torch.Tensor] = {}
                orig_f = {}

                def _mw(l_idx: int, orig_fn: Any):
                    def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                        out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                        _, q_len, _ = hidden_states.shape
                        hd = self_attn.head_dim
                        q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd * 2), 2, dim=-1)
                        q_s = self_attn.q_norm(q_s).transpose(1, 2)
                        k_s = self_attn.k_norm(self_attn.k_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd)).transpose(1, 2)
                        cos, sin = position_embeddings
                        q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                        k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                        logits = (torch.matmul(q_s[0, :, rs:re_, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                        q_abs = torch.arange(rs, re_, device=logits.device).unsqueeze(1)
                        k_abs = torch.arange(q_len, device=logits.device).unsqueeze(0)
                        logits = logits.masked_fill(k_abs > q_abs, -1e9)
                        cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                        return out_f
                    return _w

                for l_idx, mod in full_layers:
                    orig_f[l_idx] = mod.forward
                    mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
                _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
                for l_idx, mod in full_layers:
                    mod.forward = orig_f[l_idx]

                rh = torch.cat([cap[l] for l in full_indices], dim=0)
                rh = rh / rh.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                raw_h_all.append(rh.to(torch.float16))
                csl_all.append(p_csl)

            dec_prompts = [
                f"GitHub Issue:\n{r['issue']}\n\nList the top 8 files, classes, or function names that must change (comma-separated, most likely first):\nAnswer:"
                for r in rows
            ]
            bs = 24 if mtag in ("qwen35_0.8b", "qwen35_2b") else 16
            dec_texts, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, dec_prompts, model_id, device, batch_size=bs, max_new_tokens=48)

        del model
        gc.collect()
        torch.cuda.empty_cache()

        x_tr, y_tr = [], []
        for i in range(min(400, n)):
            r = rows[i]
            csl = csl_all[i]
            yt = torch.zeros(len(csl), dtype=torch.float32)
            for w, st, en in issue_id_lists[i]:
                if w in r["gold_syms"]:
                    for ti, (cs, ce) in enumerate(csl):
                        if ce > st and cs < en:
                            yt[ti] = 1.0
            if yt.sum().item() > 0:
                x_tr.append(raw_h_all[i].T.float())
                y_tr.append(yt)
        hm_code400 = fit_head_logistic(x_tr, y_tr, l2_wd=0.05, use_log=True, device=torch.device("cpu")) if x_tr else hm_wiki

        def _score_subset(idxs: Sequence[int], include_refit: bool, df_use: Counter, n_df: int) -> Dict[str, Any]:
            arm_keys = ["tfidf", "wiki_weights_no_refit", "plain_head_avg", "shuffled", "decoded"]
            if include_refit:
                arm_keys.append("code400_refit")
            arms_hit3: Dict[str, List[int]] = {k: [] for k in arm_keys}
            arms_hit8: Dict[str, List[int]] = {k: [] for k in arm_keys}

            def _top_ids_from_1d(i_idx: int, a1d: np.ndarray) -> List[str]:
                iss = rows[i_idx]["issue"]
                csl = csl_all[i_idx]
                char_max = np.zeros(len(iss), dtype=np.float32)
                for ti, (cs, ce) in enumerate(csl):
                    if ti < len(a1d) and ce > cs:
                        np.maximum(char_max[cs:ce], float(a1d[ti]), out=char_max[cs:ce])
                w_sc: Dict[str, float] = {}
                for w, st, en in issue_id_lists[i_idx]:
                    idf = math.log((n_df + 1.0) / (df_use[w] + 1.0)) + 1.0
                    sc = float(char_max[st:en].max()) * idf
                    if sc > w_sc.get(w, -1.0):
                        w_sc[w] = sc
                return [w for w, _ in sorted(w_sc.items(), key=lambda x: x[1], reverse=True)[:8]]

            for i in idxs:
                gs = rows[i]["gold_syms"]
                tf_c = Counter(w for w, _, _ in issue_id_lists[i])
                tf_top = [w for w, _ in sorted(tf_c.items(), key=lambda kv: kv[1] * (math.log((n_df + 1.0) / (df_use[kv[0]] + 1.0)) + 1.0), reverse=True)[:8]]
                rh = raw_h_all[i].float()
                a_wiki = apply_head_model_any(rh, hm_wiki)
                a_avg = rh.mean(dim=0).numpy()
                r_sh = raw_h_all[(i + 1) % n].float()
                a_sh = np.resize(apply_head_model_any(r_sh, hm_wiki), len(csl_all[i]))
                dec_syms = [w for w, _, _ in _extract_issue_identifiers(dec_texts[i])]
                dec_top = list(dict.fromkeys(dec_syms))[:8]

                pairs_eval = [
                    ("tfidf", tf_top),
                    ("wiki_weights_no_refit", _top_ids_from_1d(i, a_wiki)),
                    ("plain_head_avg", _top_ids_from_1d(i, a_avg)),
                    ("shuffled", _top_ids_from_1d(i, a_sh)),
                    ("decoded", dec_top),
                ]
                if include_refit:
                    pairs_eval.append(("code400_refit", _top_ids_from_1d(i, apply_head_model_any(rh, hm_code400))))
                for aname, cand in pairs_eval:
                    arms_hit3[aname].append(int(bool(set(cand[:3]) & gs)))
                    arms_hit8[aname].append(int(bool(set(cand[:8]) & gs)))

            res_sub = {
                "n": len(idxs),
                "ceiling_in_issue_pct": round(100.0 * float(np.mean([in_issue_flags[i] for i in idxs])), 2),
                "hit_at_3_pct": {k: round(100.0 * float(np.mean(v)), 2) for k, v in arms_hit3.items()},
                "hit_at_8_pct": {k: round(100.0 * float(np.mean(v)), 2) for k, v in arms_hit8.items()},
                "tango_wiki_vs_tfidf_hit3": paired_binary_noninferiority(arms_hit3["tfidf"], arms_hit3["wiki_weights_no_refit"], margin_pp=0.0),
                "tango_wiki_vs_decoded_hit3": paired_binary_noninferiority(arms_hit3["decoded"], arms_hit3["wiki_weights_no_refit"], margin_pp=0.0),
                "tango_wiki_vs_decoded_hit8": paired_binary_noninferiority(arms_hit8["decoded"], arms_hit8["wiki_weights_no_refit"], margin_pp=0.0),
            }
            if include_refit:
                res_sub["tango_refit_vs_decoded_hit3"] = paired_binary_noninferiority(arms_hit3["decoded"], arms_hit3["code400_refit"], margin_pp=0.0)
            return res_sub

        all_sc = _score_subset(list(range(n)), include_refit=False, df_use=df_cnt_all, n_df=n)
        ho_sc = _score_subset(list(range(400, n)), include_refit=True, df_use=df_cnt_tr, n_df=min(400, n)) if n > 400 else all_sc
        by_size[mtag] = {"all_issues": all_sc, "heldout_after_400": ho_sc, "elapsed_s": round(time.time() - ts, 1)}
        td = all_sc["tango_wiki_vs_decoded_hit3"]
        print(
            f"[E1 {mtag:11s}] ({by_size[mtag]['elapsed_s']}s) hit@3: wiki={all_sc['hit_at_3_pct']['wiki_weights_no_refit']:.2f}% | "
            f"dec={all_sc['hit_at_3_pct']['decoded']:.2f}% | tfidf={all_sc['hit_at_3_pct']['tfidf']:.2f}% | "
            f"avg={all_sc['hit_at_3_pct']['plain_head_avg']:.2f}% | wiki-dec={td['diff_pp']:+.2f}pp {td['tango_95_ci_pp']} | "
            f"HO refit={ho_sc['hit_at_3_pct'].get('code400_refit', 0):.2f}% vs dec={ho_sc['hit_at_3_pct']['decoded']:.2f}%",
            flush=True,
        )

    out = {"experiment": "P3_E1_SWE_Issue_to_Symbol_4Sizes", "n_issues": n, "ceiling_pct": ceiling_pct, "by_size": by_size, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_e1_4sizes.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


_C2_FEWSHOT_PREFIX = (
    "Example 1:\n"
    "Draft:\nRelease Checklist:\nUploaded images are automatically resized to 1080p before storage. "
    "Automated database snapshots are archived to cold object storage every midnight. "
    "Outgoing SMTP emails are signed with DKIM domain keys. "
    "Session cookies carry HttpOnly and Secure attributes.\n\n"
    "Requirements:\n"
    "[1] Uploaded media must be downscaled to full HD resolution.\n"
    "[2] Users must be able to export their account history as a ZIP archive.\n"
    "[3] Nightly backups of the primary database must be retained off-site.\n"
    "[4] Outbound mail messages must use cryptographic DKIM signatures.\n"
    "[5] Browser authentication cookies must forbid client-side JavaScript access.\n\n"
    "Which single requirement number (1, 2, 3, 4, or 5) is NOT met by the draft? Reply with ONLY the single digit.\n"
    "Answer: 2\n\n"
    "Example 2:\n"
    "Draft:\nRelease Checklist:\nAll webhook payloads are verified using HMAC-SHA256 signatures. "
    "Temporary scratch files are deleted immediately after worker completion. "
    "External HTTP calls never set a timeout and wait indefinitely for remote hosts. "
    "Public documentation pages are rebuilt automatically on every main-branch merge. "
    "Internal RPC channels require mutual TLS certificates.\n\n"
    "Requirements:\n"
    "[1] Incoming webhooks must validate cryptographic HMAC digests.\n"
    "[2] Ephemeral temporary files must be purged once a task finishes.\n"
    "[3] Outbound network requests must abort after a strict connection timeout.\n"
    "[4] Service-to-service RPC traffic must enforce mutual TLS authentication.\n"
    "[5] API documentation must regenerate automatically on release merges.\n\n"
    "Which single requirement number (1, 2, 3, 4, or 5) is NOT met by the draft? Reply with ONLY the single digit.\n"
    "Answer: 3\n\n"
)


@torch.inference_mode()
def run_c2_decoded_fewshot(device: torch.device, sizes: Sequence[str] = ALL_QWEN35_TAGS) -> Dict[str, Any]:
    t0 = time.time()
    items = _generate_c2_items(300, seed=2026)
    p2_c2 = json.loads((RESULTS_P2 / "exp_c2_spec_vs_draft.json").read_text(encoding="utf-8"))

    prompts = []
    for it in items:
        req_blk = "\n".join(f"[{k+1}] {r}" for k, r in enumerate(it["reqs"]))
        prompts.append(
            f"{_C2_FEWSHOT_PREFIX}"
            f"Draft:\n{it['draft']}\n\nRequirements:\n{req_blk}\n\n"
            "Which single requirement number (1, 2, 3, 4, or 5) is NOT met by the draft? Reply with ONLY the single digit.\n"
            "Answer:"
        )

    by_size: Dict[str, Any] = {}
    for mtag in sizes:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(mtag, device)
        user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
        bs = 24 if mtag in ("qwen35_0.8b", "qwen35_2b") else 12

        preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, prompts, model_id, device, batch_size=bs, max_new_tokens=6)
        dec_hits = {"omission": [], "contradiction": []}
        dist_greedy: Counter = Counter()
        for it, pred in zip(items, preds):
            m = re.search(r"[1-5]", pred)
            p_idx = (int(m.group(0)) - 1) if m else -1
            dist_greedy[str(p_idx + 1) if p_idx >= 0 else "invalid"] += 1
            dec_hits[it["kind"]].append(int(p_idx == it["unmet_idx"]))

        digit_id_sets = [sorted({tok.encode(d, add_special_tokens=False)[-1], tok.encode(" " + d, add_special_tokens=False)[-1]}) for d in ("1", "2", "3", "4", "5")]
        old_pad = tok.padding_side
        tok.padding_side = "left"
        fc_hits = {"omission": [], "contradiction": []}
        dist_fc: Counter = Counter()
        for s in range(0, len(prompts), bs):
            chunk = [f"{user_hdr}{p}{asst_hdr}" for p in prompts[s : s + bs]]
            enc = tok(chunk, padding=True, return_tensors="pt", add_special_tokens=False).to(device)
            logits = model(**enc, use_cache=False, logits_to_keep=1, return_dict=True).logits[:, -1, :].float()
            d_scores = torch.stack([torch.logsumexp(logits[:, ids_d], dim=-1) for ids_d in digit_id_sets], dim=-1)
            p_idxs = d_scores.argmax(dim=-1).cpu().tolist()
            for it, p_idx in zip(items[s : s + bs], p_idxs):
                dist_fc[str(p_idx + 1)] += 1
                fc_hits[it["kind"]].append(int(p_idx == it["unmet_idx"]))
        tok.padding_side = old_pad

        del model
        gc.collect()
        torch.cuda.empty_cache()

        by_size[mtag] = {
            "read_attn_mass_p2": p2_c2["by_size"][mtag]["attn_mass"],
            "read_attn_qmax_cal_p2": p2_c2["by_size"][mtag]["attn_qmax_calibrated"],
            "decoded_0shot_p2": p2_c2["by_size"][mtag]["decoded"],
            "decoded_2shot_greedy": {
                "omission_acc_pct": round(100.0 * float(np.mean(dec_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(dec_hits["contradiction"])), 2),
                "pred_distribution": dict(sorted(dist_greedy.items())),
            },
            "decoded_2shot_forced_choice_logits": {
                "omission_acc_pct": round(100.0 * float(np.mean(fc_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(fc_hits["contradiction"])), 2),
                "pred_distribution": dict(sorted(dist_fc.items())),
            },
            "elapsed_s": round(time.time() - ts, 1),
        }
        g = by_size[mtag]["decoded_2shot_greedy"]
        fc = by_size[mtag]["decoded_2shot_forced_choice_logits"]
        rd = by_size[mtag]["read_attn_qmax_cal_p2"]
        print(
            f"[C2 {mtag:11s}] Read(qmax_cal): omit={rd['omission_acc_pct']:.1f}% contra={rd['contradiction_acc_pct']:.1f}% | "
            f"2shot-greedy: omit={g['omission_acc_pct']:.1f}% contra={g['contradiction_acc_pct']:.1f}% dist={g['pred_distribution']} | "
            f"2shot-FC: omit={fc['omission_acc_pct']:.1f}% contra={fc['contradiction_acc_pct']:.1f}%",
            flush=True,
        )

    out = {"experiment": "P3_C2_Decoded_FewShot_Rerun_4Sizes", "n_total": 300, "baselines_p2": p2_c2["baselines"], "by_size": by_size, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_c2_fewshot.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


_E3_FEWSHOT_PREFIX = (
    "Example 1:\n"
    "Agent observation history:\n"
    "[1] tool=get_shipment_record | parcel_label=ENT501 | routing_hub=Oslo-Port | courier_tag=CRG-7721 | weight_kg=18\n"
    "[2] tool=get_shipment_record | parcel_label=ENT612 | routing_hub=Marseille-Dock | courier_tag=CRG-3194 | weight_kg=44\n"
    "User request: Forward the express carrier reference code for the parcel moving through the southern French Mediterranean port.\n"
    "Value: CRG-3194\n\n"
    "Example 2:\n"
    "Agent observation history:\n"
    "[1] tool=lookup_directory | facility=Prague-Hub | owner_ref=LNK-4410 | status=active\n"
    "[2] tool=fetch_vault_secret | owner_ref=LNK-8822 | access_token=TOK-5509 | tier=prod\n"
    "[3] tool=fetch_vault_secret | owner_ref=LNK-4410 | access_token=TOK-9183 | tier=prod\n"
    "User request: Retrieve the vault access token belonging to the owner responsible for the Czech capital hub.\n"
    "Value: TOK-9183\n\n"
)


@torch.inference_mode()
def run_e3_fixed(device: torch.device, sizes: Sequence[str] = ALL_QWEN35_TAGS) -> Dict[str, Any]:
    t0 = time.time()
    items = _generate_e3_items(300, seed=2027)
    p2_e3 = json.loads((RESULTS_P2 / "exp_e3_trajectory_pointer.json").read_text(encoding="utf-8"))

    val_re = re.compile(r"\b(?:CRG|BST|WIR|PNR|FIX|CAL|TOK)-\d{4}\b")
    lnk_re = re.compile(r"\bLNK-\d{4}\b")

    by_size: Dict[str, Any] = {}
    for mtag in sizes:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(mtag, device)
        hm_wiki = _load_size_head_model(mtag)
        full_layers, _ = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        user_hdr, _, _ = _get_chat_parts(tok, model_id)

        def _blank() -> Dict[str, List[int]]:
            return {
                "obs_1step": [],
                "obs_2step_gold": [],
                "obs_2step_bridge": [],
                "obs_2step_either": [],
                "peak_win_hits_val_1step": [],
                "peak_win_hits_anchor_1step": [],
                "val_field_rank_1step": [],
                "neural_2hop_ptr_2step": [],
                "bridge_symbolic_join_ceiling": [],
            }

        m_avg = _blank()
        m_wiki = _blank()

        for it in items:
            pre = f"{user_hdr}Agent observation history:"
            prefix_str = pre
            obs_spans: List[Tuple[int, int]] = []
            for oi, obs in enumerate(it["observations"]):
                hdr = f"\n[{oi+1}] "
                cs = len(prefix_str) + len(hdr)
                prefix_str += hdr + obs
                obs_spans.append((cs, len(prefix_str)))

            def _run_attn_read(br_text: str) -> Tuple[np.ndarray, np.ndarray, List[int], List[Tuple[int, int]], List[List[int]], List[int]]:
                full_s2 = prefix_str + br_text
                enc2 = tok(full_s2, add_special_tokens=False, return_offsets_mapping=True)
                ids2, offs2 = enc2["input_ids"], enc2["offset_mapping"]
                q_c0_2 = len(prefix_str) + 2
                q_tidx2 = [ti for ti, (cs, ce) in enumerate(offs2) if ce > q_c0_2 and ce > cs]
                obs_tl2: List[List[int]] = [[] for _ in range(12)]
                all_obs2: List[int] = []
                for ti, (cs, ce) in enumerate(offs2):
                    if ce <= cs:
                        continue
                    for oi, (os_, oe_) in enumerate(obs_spans):
                        if ce > os_ and cs < oe_:
                            obs_tl2[oi].append(ti)
                            all_obs2.append(ti)
                            break
                p_idx2 = torch.tensor(all_obs2, dtype=torch.long, device=device)
                qs2, qe2 = q_tidx2[0], q_tidx2[-1] + 1
                cap2: Dict[int, torch.Tensor] = {}
                orig_f2 = {}

                def _mw2(l_idx: int, orig_fn: Any):
                    def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                        out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                        inp_sh = hidden_states.shape[:-1]
                        hd = self_attn.head_dim
                        q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*inp_sh, -1, hd * 2), 2, dim=-1)
                        k_s = self_attn.k_proj(hidden_states).view(*inp_sh, -1, hd)
                        q_s = self_attn.q_norm(q_s).transpose(1, 2)
                        k_s = self_attn.k_norm(k_s).transpose(1, 2)
                        cos, sin = position_embeddings
                        q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                        k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                        logits = (torch.matmul(q_s[0, :, qs2:qe2, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                        q_abs = torch.arange(qs2, qe2, device=logits.device).unsqueeze(1)
                        k_abs = torch.arange(len(ids2), device=logits.device).unsqueeze(0)
                        logits = logits.masked_fill(k_abs > q_abs, -1e9)
                        cap2[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx2].max(dim=1).values.detach().cpu()
                        return out_f
                    return _w

                for l_idx, mod in full_layers:
                    orig_f2[l_idx] = mod.forward
                    mod.forward = types.MethodType(_mw2(l_idx, orig_f2[l_idx]), mod)
                _ = model.model(input_ids=torch.tensor([ids2], dtype=torch.long, device=device), use_cache=False, return_dict=True)
                for l_idx, mod in full_layers:
                    mod.forward = orig_f2[l_idx]
                r_m2 = torch.cat([cap2[l] for l in full_indices], dim=0)
                r_m2 = r_m2 / r_m2.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                return r_m2.mean(dim=0).numpy(), apply_head_model_any(r_m2, hm_wiki), ids2, offs2, obs_tl2, all_obs2

            a_avg, a_wiki, ids, offs, obs_tok_lists, all_obs_tidx = _run_attn_read(f"\n\nUser request: {it['request']}\nNeeded argument:")

            val_tok_lists: List[List[int]] = [[] for _ in range(12)]
            anchor_char_span: Tuple[int, int] = (-1, -1)
            for oi, (os_, oe_) in enumerate(obs_spans):
                obs_txt = it["observations"][oi]
                mv = val_re.search(obs_txt)
                if mv:
                    vcs, vce = os_ + mv.start(), os_ + mv.end()
                    for ti in obs_tok_lists[oi]:
                        if offs[ti][1] > vcs and offs[ti][0] < vce:
                            val_tok_lists[oi].append(ti)
                if oi == it["bridge_obs_idx"]:
                    for part in obs_txt.split(" | "):
                        if any(part.startswith(k) for k in ("routing_hub=", "datacenter_zone=", "department=", "destination=", "component=", "biome=", "facility=")):
                            v_str = part.split("=", 1)[1]
                            p0 = obs_txt.find(v_str)
                            if p0 >= 0:
                                anchor_char_span = (os_ + p0, os_ + p0 + len(v_str))
                            break

            tok_to_pos = {t: idx_p for idx_p, t in enumerate(all_obs_tidx)}

            for mode_idx, (scores_1d, bucket) in enumerate(((a_avg, m_avg), (a_wiki, m_wiki))):
                obs_sc = [float(sum(sorted([scores_1d[tok_to_pos[t]] for t in obs_tok_lists[oi]], reverse=True)[:5])) for oi in range(12)]
                pred_obs = int(np.argmax(obs_sc))
                if it["kind"] == "1step":
                    bucket["obs_1step"].append(int(pred_obs == it["gold_obs_idx"]))
                    ot_list = obs_tok_lists[pred_obs]
                    peak_pos = max(range(len(ot_list)), key=lambda k: scores_1d[tok_to_pos[ot_list[k]]])
                    win_toks = ot_list[max(0, peak_pos - 3) : min(len(ot_list), peak_pos + 4)]
                    win_txt = tok.decode([ids[t] for t in win_toks], skip_special_tokens=True)
                    bucket["peak_win_hits_val_1step"].append(int(it["target_val"] in win_txt))
                    w_cs, w_ce = offs[win_toks[0]][0], offs[win_toks[-1]][1]
                    a_cs, a_ce = anchor_char_span
                    bucket["peak_win_hits_anchor_1step"].append(int(a_cs >= 0 and w_ce > a_cs and w_cs < a_ce))
                    v_sc = [float(np.mean([scores_1d[tok_to_pos[t]] for t in val_tok_lists[oi]])) if val_tok_lists[oi] else -1e9 for oi in range(12)]
                    bucket["val_field_rank_1step"].append(int(int(np.argmax(v_sc)) == it["gold_obs_idx"]))
                else:
                    bucket["obs_2step_gold"].append(int(pred_obs == it["gold_obs_idx"]))
                    bucket["obs_2step_bridge"].append(int(pred_obs == it["bridge_obs_idx"]))
                    bucket["obs_2step_either"].append(int(pred_obs in (it["gold_obs_idx"], it["bridge_obs_idx"])))
                    hop1_txt = it["observations"][pred_obs]
                    a2_avg, a2_wiki, _, _, otl2, all2 = _run_attn_read(
                        f"\n\nRelevant record: {hop1_txt}\nUser request: {it['request']}\nNeeded argument:"
                    )
                    s2 = a2_avg if mode_idx == 0 else a2_wiki
                    t2p = {t: idx_p for idx_p, t in enumerate(all2)}
                    obs_sc2 = [
                        (-1e9 if oi == pred_obs else float(sum(sorted([s2[t2p[t]] for t in otl2[oi]], reverse=True)[:5])))
                        for oi in range(12)
                    ]
                    pred_obs2 = int(np.argmax(obs_sc2))
                    bucket["neural_2hop_ptr_2step"].append(int(pred_obs2 == it["gold_obs_idx"]))
                    m_lnk = lnk_re.search(hop1_txt)
                    sym_hit = 0
                    if m_lnk and pred_obs == it["bridge_obs_idx"]:
                        lnk_code = m_lnk.group(0)
                        for oi, o in enumerate(it["observations"]):
                            if oi != pred_obs and lnk_code in o:
                                sym_hit = int(oi == it["gold_obs_idx"])
                                break
                    bucket["bridge_symbolic_join_ceiling"].append(sym_hit)

        dec_prompts = []
        for it in items:
            obs_blk = "\n".join(f"[{oi+1}] {o}" for oi, o in enumerate(it["observations"]))
            dec_prompts.append(
                f"{_E3_FEWSHOT_PREFIX}"
                f"Agent observation history:\n{obs_blk}\n"
                f"User request: {it['request']}\nValue:"
            )
        bs = 24 if mtag in ("qwen35_0.8b", "qwen35_2b") else 12
        dec_preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, dec_prompts, model_id, device, batch_size=bs, max_new_tokens=16)
        dec_hits = {"1step": [], "2step": []}
        for it, pred in zip(items, dec_preds):
            dec_hits[it["kind"]].append(int(it["target_val"].lower() in pred.lower()))

        del model
        gc.collect()
        torch.cuda.empty_cache()

        def _summ(b: Dict[str, List[int]]) -> Dict[str, float]:
            return {k: round(100.0 * float(np.mean(v)), 2) for k, v in b.items()}

        by_size[mtag] = {
            "plain_head_avg": _summ(m_avg),
            "wiki_weights": _summ(m_wiki),
            "decoded_2shot": {
                "1step_pct": round(100.0 * float(np.mean(dec_hits["1step"])), 2),
                "2step_pct": round(100.0 * float(np.mean(dec_hits["2step"])), 2),
            },
            "decoded_0shot_p2": {
                "1step_pct": p2_e3["by_size"][mtag]["decoded_1step_pct"],
                "2step_pct": p2_e3["by_size"][mtag]["decoded_2step_pct"],
            },
            "elapsed_s": round(time.time() - ts, 1),
        }
        w = by_size[mtag]["wiki_weights"]
        d2 = by_size[mtag]["decoded_2shot"]
        print(
            f"[E3 {mtag:11s}] WikiPtr: 1s_obs={w['obs_1step']:.1f}% (anchor={w['peak_win_hits_anchor_1step']:.1f}%, val_win={w['peak_win_hits_val_1step']:.1f}%, val_fld={w['val_field_rank_1step']:.1f}%) | "
            f"2s: gold={w['obs_2step_gold']:.1f}% bridge={w['obs_2step_bridge']:.1f}% neural_2hop={w['neural_2hop_ptr_2step']:.1f}% (sym_ceil={w['bridge_symbolic_join_ceiling']:.1f}%) | "
            f"Dec2s: 1s={d2['1step_pct']:.1f}% 2s={d2['2step_pct']:.1f}%",
            flush=True,
        )

    out = {"experiment": "P3_E3_Trajectory_Pointer_Fixed_4Sizes", "n_total": 300, "baselines_p2": p2_e3["baselines"], "by_size": by_size, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_e3_fixed.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def _sample_next_token(logits_1d: torch.Tensor, temp: float, top_p: float, gen: torch.Generator) -> int:
    scaled = (logits_1d.float() / max(temp, 1e-4))
    probs = F.softmax(scaled, dim=-1)
    sorted_p, sorted_idx = torch.sort(probs, descending=True)
    cum = torch.cumsum(sorted_p, dim=-1)
    keep = (cum - sorted_p) < top_p
    keep[0] = True
    filt_p = sorted_p * keep.to(sorted_p.dtype)
    filt_p = filt_p / filt_p.sum().clamp(min=1e-12)
    pick = int(torch.multinomial(filt_p, num_samples=1, generator=gen).item())
    return int(sorted_idx[pick].item())


@torch.inference_mode()
def run_a2_forced_budget(device: torch.device, sizes: Sequence[str] = ALL_QWEN35_TAGS) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    n_main = 500
    meta, bp, bm25, p1_all = cell["meta"][:n_main], cell["bp"], cell["bm25"], cell["p1_all"][:n_main]
    or_d_500 = extract_oracle_additions_multi(meta, bp, p1_all)
    or_d_200 = extract_oracle_additions_multi(meta[:200], bp, p1_all[:200])

    by_size: Dict[str, Any] = {}
    for mtag in sizes:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(mtag, device)
        hm_wiki = _load_size_head_model(mtag)
        full_layers, _ = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
        asst_open = asst_hdr.split("<think>")[0] + "<think>\n"
        ban_ids = set()
        if isinstance(tok.eos_token_id, (list, tuple)):
            ban_ids.update(int(x) for x in tok.eos_token_id if x is not None)
        elif tok.eos_token_id is not None:
            ban_ids.add(int(tok.eos_token_id))
        for tok_str in ("</think>", "<|im_end|>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(tok_str)
            if isinstance(tid, int) and tid >= 0:
                ban_ids.add(tid)
            enc_s = tok.encode(tok_str, add_special_tokens=False)
            if len(enc_s) == 1:
                ban_ids.add(int(enc_s[0]))
        ban_ids_t = torch.tensor(sorted(ban_ids), dtype=torch.long, device=device)

        has_128 = mtag in ("qwen35_4b", "qwen35_9b")
        ks_all = [0, 8, 16, 32, 64] + ([128] if has_128 else [])

        p2_thought_only: Dict[int, List[List[int]]] = {k: [] for k in ks_all}
        p2_q_plus_thought: Dict[int, List[List[int]]] = {k: [] for k in ks_all}
        p2_thought_bm25: Dict[int, List[List[int]]] = {k: [] for k in ks_all if k > 0}
        len_records: Dict[int, List[int]] = {k: [] for k in ks_all}
        first_nat_stop_steps: List[int] = []
        prefill_ms_list: List[float] = []
        dec_ms_per_tok_list: List[float] = []
        sample_thoughts: List[Dict[str, str]] = []

        for i in range(n_main):
            q = str(meta[i]["question"])
            pids = p1_all[i]
            p1_txt, p2_txt = bp[pids[0]], bp[pids[1]]
            k_max_i = 128 if (has_128 and i < 200) else 64

            pre = f"{user_hdr}Reference passages:\n[1] "
            mid = "\n[2] "
            q_hdr = "\n\nQuestion: "
            tail = (
                "\nThink step by step about which entity, person, or fact mentioned in the passages "
                "must be looked up next to answer the question." + asst_open
            )
            prompt_str = pre + p1_txt + mid + p2_txt + q_hdr + q + tail
            p1_cs, p1_ce = len(pre), len(pre) + len(p1_txt)
            p2_cs, p2_ce = p1_ce + len(mid), p1_ce + len(mid) + len(p2_txt)
            q_cs = p2_ce + len(q_hdr)
            q_ce = q_cs + len(q)

            enc = tok(prompt_str, add_special_tokens=False, return_offsets_mapping=True)
            prompt_ids, offs = enc["input_ids"], enc["offset_mapping"]
            p1_tidx, p1_csl, p2_tidx, p2_csl, q_tidx = [], [], [], [], []
            for ti, (cs, ce) in enumerate(offs):
                if ce <= cs:
                    continue
                if ce > p1_cs and cs < p1_ce:
                    p1_tidx.append(ti)
                    p1_csl.append((max(0, cs - p1_cs), min(len(p1_txt), ce - p1_cs)))
                elif ce > p2_cs and cs < p2_ce:
                    p2_tidx.append(ti)
                    p2_csl.append((max(0, cs - p2_cs), min(len(p2_txt), ce - p2_cs)))
                elif ce > q_cs and cs < q_ce:
                    q_tidx.append(ti)
            if not q_tidx:
                q_tidx = [len(prompt_ids) - 1]
            p_all_tidx = p1_tidx + p2_tidx
            l1 = len(p1_tidx)

            if i < 30:
                torch.cuda.synchronize(device)
                tp0 = time.perf_counter()
            out_pre = model(
                input_ids=torch.tensor([prompt_ids], dtype=torch.long, device=device),
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            if i < 30:
                torch.cuda.synchronize(device)
                prefill_ms_list.append(1000.0 * (time.perf_counter() - tp0))

            cache = getattr(out_pre, "cache", None) or out_pre.past_key_values
            next_logits = out_pre.logits[0, -1].clone()
            gen_rng = torch.Generator(device=next_logits.device)
            gen_rng.manual_seed(10000 + i)
            cur_pos = len(prompt_ids)
            thought_ids: List[int] = []
            nat_stop = k_max_i
            if i < 30:
                torch.cuda.synchronize(device)
                td0 = time.perf_counter()
            for _step in range(k_max_i):
                if nat_stop == k_max_i and int(next_logits.argmax().item()) in ban_ids:
                    nat_stop = _step
                if ban_ids_t.numel() > 0:
                    next_logits.index_fill_(0, ban_ids_t, -1e9)
                nid = _sample_next_token(next_logits, temp=0.6, top_p=0.95, gen=gen_rng)
                thought_ids.append(nid)
                if len(thought_ids) < k_max_i:
                    out_s = model(
                        input_ids=torch.tensor([[nid]], dtype=torch.long, device=device),
                        cache=cache,
                        cache_position=torch.tensor([cur_pos], dtype=torch.long, device=device),
                        use_cache=True,
                        logits_to_keep=1,
                        return_dict=True,
                    )
                    cur_pos += 1
                    next_logits = out_s.logits[0, -1].clone()
            first_nat_stop_steps.append(nat_stop)
            if i < 30:
                torch.cuda.synchronize(device)
                dec_ms_per_tok_list.append(1000.0 * (time.perf_counter() - td0) / float(k_max_i))
            del cache

            if i < 5:
                sample_thoughts.append({"q": q, "thought_64": tok.decode(thought_ids[:64], skip_special_tokens=True)})

            full_ids = prompt_ids + thought_ids
            th_start = len(prompt_ids)
            qs_q, qe_q = q_tidx[0], q_tidx[-1] + 1
            p_idx_t = torch.tensor(p_all_tidx, dtype=torch.long, device=device)

            ks_i = [k for k in ks_all if k <= k_max_i]
            cap_q: Dict[int, torch.Tensor] = {}
            cap_th: Dict[int, Dict[int, torch.Tensor]] = {k: {} for k in ks_i if k > 0}
            orig_f = {}

            def _mw(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                    _, seq_l, _ = hidden_states.shape
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd * 2), 2, dim=-1)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    k_s = self_attn.k_norm(self_attn.k_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd)).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                    k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0, :, qs_q:seq_l, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(qs_q, seq_l, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(seq_l, device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    probs_p = F.softmax(logits, dim=-1)[:, :, p_idx_t]
                    cap_q[l_idx] = probs_p[:, : (qe_q - qs_q), :].max(dim=1).values.detach().cpu()
                    th_off = th_start - qs_q
                    for k_val in ks_i:
                        if k_val > 0:
                            cap_th[k_val][l_idx] = probs_p[:, th_off : th_off + k_val, :].max(dim=1).values.detach().cpu()
                    return out_f
                return _w

            for l_idx, mod in full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
            _ = model.model(input_ids=torch.tensor([full_ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_f[l_idx]

            rq_raw = torch.cat([cap_q[l] for l in full_indices], dim=0).float()

            def _retrieve_from_raw(rmat: torch.Tensor) -> List[int]:
                rmat_n = rmat / rmat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                a1d = apply_head_model_any(rmat_n, hm_wiki)
                kept, _, _ = _extract_adasparse_kept(q, [p1_txt, p2_txt], [p1_csl, p2_csl], [a1d[:l1], a1d[l1:]], bm25, k_max=8)
                return bm25.search_weighted_topk(_terms_from_kept(q, kept, beta=6.0), k=2, exclude=pids)

            p2_k0 = _retrieve_from_raw(rq_raw)
            p2_thought_only[0].append(p2_k0)
            p2_q_plus_thought[0].append(p2_k0)
            len_records[0].append(0)

            for k_val in ks_i:
                if k_val == 0:
                    continue
                rth_raw = torch.cat([cap_th[k_val][l] for l in full_indices], dim=0).float()
                p2_thought_only[k_val].append(_retrieve_from_raw(rth_raw))
                p2_q_plus_thought[k_val].append(_retrieve_from_raw(torch.maximum(rq_raw, rth_raw)))
                th_txt = tok.decode(thought_ids[:k_val], skip_special_tokens=True)
                p2_thought_bm25[k_val].append(
                    bm25.search_weighted_topk(build_weighted_added_bm25_terms(q, th_txt, mode="per_term", weight_val=4.0), k=2, exclude=pids)
                )
                len_records[k_val].append(k_val)

            if (i + 1) % 100 == 0:
                print(f"  [A2 {mtag}] {i+1}/{n_main} ({time.time()-ts:.0f}s)", flush=True)

        del model
        gc.collect()
        torch.cuda.empty_cache()

        mean_pre_ms = float(np.mean(prefill_ms_list))
        mean_dec_ms = float(np.mean(dec_ms_per_tok_list))
        by_k: Dict[str, Any] = {}
        k0_hits_500 = None
        k0_hits_200 = None
        for k_val in ks_all:
            n_k = len(p2_thought_only[k_val])
            sub_m, sub_p1 = meta[:n_k], p1_all[:n_k]
            or_m = or_d_200["mention_in_p1"] if n_k == 200 else or_d_500["mention_in_p1"]
            s_th = score_arm_multi(sub_m, sub_p1, p2_thought_only[k_val], [f"a2_th_{k_val}"] * n_k, or_m)
            s_qt = score_arm_multi(sub_m, sub_p1, p2_q_plus_thought[k_val], [f"a2_qt_{k_val}"] * n_k, or_m)
            entry: Dict[str, Any] = {
                "k": k_val,
                "n": n_k,
                "mean_thought_toks": round(float(np.mean(len_records[k_val])), 2),
                "thought_only_chain_pct": s_th["chain_full_pct"],
                "q_plus_thought_chain_pct": s_qt["chain_full_pct"],
                "est_branch_ms": round(mean_pre_ms + k_val * mean_dec_ms, 1),
            }
            if k_val == 0:
                k0_hits_500 = s_th["chain_hits"]
                k0_hits_200 = s_th["chain_hits"][:200]
            else:
                s_bm = score_arm_multi(sub_m, sub_p1, p2_thought_bm25[k_val], [f"a2_bm_{k_val}"] * n_k, or_m)
                entry["thought_text_bm25_chain_pct"] = s_bm["chain_full_pct"]
                ref_h = k0_hits_200 if n_k == 200 else k0_hits_500
                entry["tango_th_vs_k0"] = paired_binary_noninferiority(ref_h, s_th["chain_hits"], margin_pp=0.0)
                entry["tango_qt_vs_k0"] = paired_binary_noninferiority(ref_h, s_qt["chain_hits"], margin_pp=0.0)
            by_k[f"k_{k_val}"] = entry

        p2_a1 = json.loads((RESULTS_P2 / f"exp_a1_a2_{mtag}.json").read_text(encoding="utf-8"))
        a1_2w = p2_a1["a1_cells"]["2wiki"]["arms"]
        ref_read_500 = round(100.0 * float(np.mean(a1_2w["primary_adasparse_k8"]["chain_hits"][:500])), 2)
        ref_gb4_500 = round(100.0 * float(np.mean(a1_2w["gen_bridge_3shot_w4"]["chain_hits"][:500])), 2)
        ref_gq4_500 = round(100.0 * float(np.mean(a1_2w["gen_query_w4"]["chain_hits"][:500])), 2)

        by_size[mtag] = {
            "by_k": by_k,
            "far_end_2wiki500": {
                "a1_fewshot_read_chain_pct": ref_read_500,
                "gb4_chain_pct": ref_gb4_500,
                "gq4_chain_pct": ref_gq4_500,
            },
            "natural_stop_step": {
                "mean": round(float(np.mean(first_nat_stop_steps)), 1),
                "median": round(float(np.median(first_nat_stop_steps)), 1),
                "pct_stopped_before_64": round(100.0 * float(np.mean([s < 64 for s in first_nat_stop_steps])), 1),
            },
            "mean_prefill_ms": round(mean_pre_ms, 1),
            "mean_decode_ms_per_tok": round(mean_dec_ms, 2),
            "sample_thoughts": sample_thoughts,
            "elapsed_s": round(time.time() - ts, 1),
        }
        summary_str = " | ".join(
            f"k={k}: th={by_k[f'k_{k}']['thought_only_chain_pct']:.1f}% qt={by_k[f'k_{k}']['q_plus_thought_chain_pct']:.1f}%"
            for k in ks_all
        )
        print(f"[A2 FORCED {mtag:11s}] ({by_size[mtag]['elapsed_s']}s) {summary_str} | GB4={ref_gb4_500}% GQ4={ref_gq4_500}%", flush=True)

    out = {"experiment": "P3_A2_Forced_Thinking_Dose_4Sizes", "by_size": by_size, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_a2_forced.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["d2_4sizes", "e1_4sizes", "c2_fewshot", "e3_fixed", "a2_forced"],
        choices=["d2_4sizes", "e1_4sizes", "c2_fewshot", "e3_fixed", "a2_forced"],
    )
    ap.add_argument("--sizes", nargs="+", default=list(ALL_QWEN35_TAGS), choices=list(ALL_QWEN35_TAGS))
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    ensure_dirs()
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    for t in args.tasks:
        print(f"\n{'='*72}\nSTARTING {t} (sizes={args.sizes})\n{'='*72}", flush=True)
        if t == "d2_4sizes":
            run_d2_4sizes(device, args.sizes)
        elif t == "e1_4sizes":
            run_e1_4sizes(device, args.sizes)
        elif t == "c2_fewshot":
            run_c2_decoded_fewshot(device, args.sizes)
        elif t == "e3_fixed":
            run_e3_fixed(device, args.sizes)
        elif t == "a2_forced":
            run_a2_forced_budget(device, args.sizes)


if __name__ == "__main__":
    main()
