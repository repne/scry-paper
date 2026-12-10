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
from scry.frozen_study.retrieval.bm25 import STOPWORDS
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts
from scry.frozen_study.experiments.common import (
    CACHE_P2,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    batched_greedy_decode_with_margin,
    compute_auroc,
    ensure_dirs,
    get_qwen35_layers,
    load_dataset_cell,
    load_qwen35_model,
)
from scry.frozen_study.experiments.phase2.exp_cpu_suite import _cv_l2_ridge_oof
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority


@torch.inference_mode()
def _score_yes_no_logit_diff(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    model_id: str,
    device: torch.device,
    batch_size: int = 24,
) -> np.ndarray:
    user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
    yes_ids = sorted({tok.encode(s, add_special_tokens=False)[-1] for s in ("Yes", "yes", " Yes")})
    no_ids = sorted({tok.encode(s, add_special_tokens=False)[-1] for s in ("No", "no", " No")})
    old_pad = tok.padding_side
    tok.padding_side = "left"
    scores: List[float] = []
    for s in range(0, len(prompts), batch_size):
        chunk = [f"{user_hdr}{p}{asst_hdr}" for p in prompts[s : s + batch_size]]
        enc = tok(chunk, padding=True, return_tensors="pt", add_special_tokens=False).to(device)
        logits = model(**enc, use_cache=False, logits_to_keep=1, return_dict=True).logits[:, -1, :].float()
        y_lse = torch.logsumexp(logits[:, yes_ids], dim=-1)
        n_lse = torch.logsumexp(logits[:, no_ids], dim=-1)
        scores.extend((y_lse - n_lse).cpu().tolist())
    tok.padding_side = old_pad
    return np.array(scores, dtype=np.float64)


@torch.inference_mode()
def run_d2_sufficiency(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    n = 400
    meta, bp, bm25 = cell["meta"][:n], cell["bp"], cell["bm25"]
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    labels: List[int] = []
    q_groups: List[int] = []
    feats_mass: List[np.ndarray] = []
    feats_qside: List[np.ndarray] = []
    feats_resid: List[np.ndarray] = []
    feats_overlap: List[np.ndarray] = []
    yn_prompts: List[str] = []
    qa_prompts: List[str] = []
    qa_aliases: List[List[str]] = []
    rng_slot = np.random.default_rng(2026)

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
            labels.append(lbl)
            q_groups.append(i)
            p_toks = set(_bm25_tok(p1_txt)) | set(_bm25_tok(p2_txt))
            ov = len(q_toks & p_toks) / max(1, len(q_toks))
            ov_p1 = len(q_toks & set(_bm25_tok(p1_txt))) / max(1, len(q_toks))
            ov_p2 = len(q_toks & set(_bm25_tok(p2_txt))) / max(1, len(q_toks))
            feats_overlap.append(np.array([ov, min(ov_p1, ov_p2), max(ov_p1, ov_p2)], dtype=np.float32))

            yn_prompts.append(
                f"Reference passages:\n[1] {p1_txt}\n[2] {p2_txt}\n\nQuestion: {q}\n"
                f"Can this question be completely answered from the two passages above? Reply only Yes or No."
            )
            qa_prompts.append(build_qa_prompt("D2b", q, [p1_txt, p2_txt]))
            qa_aliases.append(aliases)

            pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] "
            mid = "\n[2] "
            full_s = pre + p1_txt + mid + p2_txt + f"\n\nQuestion: {q}"
            p1_cs, p1_ce = len(pre), len(pre) + len(p1_txt)
            p2_cs, p2_ce = p1_ce + len(mid), p1_ce + len(mid) + len(p2_txt)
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
            feats_mass.append(q_mass.mean(dim=-1).numpy())
            feats_qside.append(np.concatenate([q_mass.min(dim=-1).values.numpy(), q_mass.std(dim=-1, unbiased=False).numpy()]))
            feats_resid.append(out_m.last_hidden_state[0, -1].detach().float().cpu().numpy())

    yn_scores = _score_yes_no_logit_diff(model, tok, yn_prompts, model_id, device, batch_size=24)
    qa_preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=24, max_new_tokens=20)
    qa_em_arr = np.array([int(compute_em_and_f1(p, al)[0]) for p, al in zip(qa_preds, qa_aliases)], dtype=np.float64)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    y_arr = np.array(labels, dtype=np.int64)
    g_arr = np.array(q_groups, dtype=np.int64)
    X_ov = np.vstack(feats_overlap)
    X_m = np.vstack(feats_mass)
    X_q = np.vstack(feats_qside)
    X_r = np.vstack(feats_resid)
    X_all = np.hstack([X_m, X_q, X_r])

    def _em_vs_cov(scores: np.ndarray, ems: np.ndarray) -> Dict[str, float]:
        ord_s = np.argsort(scores)[::-1]
        out_c = {}
        for cov in (0.2, 0.4, 0.6, 0.8, 1.0):
            k = max(1, int(round(cov * len(scores))))
            out_c[f"cov_{int(100*cov)}pct"] = round(100.0 * float(ems[ord_s[:k]].mean()), 2)
        return out_c

    tasks = {
        "nothing_0_vs_both_2": (y_arr != 1),
        "hop2_missing_1_vs_both_2": (y_arr != 0),
    }
    results_d2: Dict[str, Any] = {}
    for tname, mask in tasks.items():
        yb = (y_arr[mask] == 2).astype(np.int64)
        gb = g_arr[mask]
        em_sub = qa_em_arr[mask]
        oof_ov, auc_ov = _cv_l2_ridge_oof(X_ov[mask], yb, n_folds=5, groups=gb)
        oof_m, auc_m = _cv_l2_ridge_oof(X_m[mask], yb, n_folds=5, groups=gb)
        oof_q, auc_q = _cv_l2_ridge_oof(X_q[mask], yb, n_folds=5, groups=gb)
        oof_r, auc_r = _cv_l2_ridge_oof(X_r[mask], yb, n_folds=5, groups=gb)
        oof_all, auc_all = _cv_l2_ridge_oof(X_all[mask], yb, n_folds=5, groups=gb)
        aucs = {
            "word_overlap_nomodel": auc_ov,
            "decoded_yes_no": compute_auroc(yb, yn_scores[mask]),
            "raw_attn_mass": auc_m,
            "qside_read": auc_q,
            "last_q_resid": auc_r,
            "combined_prefill_probe": auc_all,
        }
        cov_curves = {
            "word_overlap_nomodel": _em_vs_cov(oof_ov, em_sub),
            "decoded_yes_no": _em_vs_cov(yn_scores[mask], em_sub),
            "combined_prefill_probe": _em_vs_cov(oof_all, em_sub),
        }
        results_d2[tname] = {"n_pairs": int(mask.sum()), "auroc": aucs, "em_vs_coverage": cov_curves}
        print(f"[D2 {tname}] AUROC={json.dumps(aucs)} | EM@40%cov={cov_curves['combined_prefill_probe']['cov_40pct']}%", flush=True)

    res = {
        "experiment": "D2_Sufficiency_Detection_4B",
        "n_questions": n,
        "em_by_context_type_pct": {
            "both_gold_2": round(100.0 * float(qa_em_arr[y_arr == 2].mean()), 2),
            "hop2_missing_1": round(100.0 * float(qa_em_arr[y_arr == 1].mean()), 2),
            "nothing_0": round(100.0 * float(qa_em_arr[y_arr == 0].mean()), 2),
        },
        "tasks": results_d2,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_P2 / "exp_d2_sufficiency.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _extract_patch_symbols(patch: str) -> set:
    syms = set()
    for m in re.finditer(r"^\+\+\+\s+b/([^\s]+)", patch, flags=re.MULTILINE):
        fp = m.group(1)
        base = Path(fp).stem.lower()
        if len(base) > 2:
            syms.add(base)
        for part in Path(fp).parts[-2:]:
            p_clean = Path(part).stem.lower()
            if len(p_clean) > 2 and p_clean not in ("src", "lib", "tests", "test", "__init__"):
                syms.add(p_clean)
    for m in re.finditer(r"^@@.*@@\s*(?:def|class)\s+([a-zA-Z_][a-zA-Z0-9_]*)", patch, flags=re.MULTILINE):
        syms.add(m.group(1).lower())
    for m in re.finditer(r"^[+-]\s*(?:def|class)\s+([a-zA-Z_][a-zA-Z0-9_]*)", patch, flags=re.MULTILINE):
        syms.add(m.group(1).lower())
    return syms


def _extract_issue_identifiers(txt: str) -> List[Tuple[str, int, int]]:
    out = []
    for m in re.finditer(r"[a-zA-Z_][a-zA-Z0-9_]*(?:\.py)?", txt):
        raw = m.group(0)
        low = Path(raw).stem.lower() if raw.endswith(".py") else raw.lower()
        if len(low) <= 2 or low in STOPWORDS:
            continue
        if "_" in raw or any(c.isupper() for c in raw[1:]) or raw.endswith(".py") or len(low) >= 4:
            out.append((low, m.start(), m.end()))
    return out


def run_e1_swe_issue_to_symbol(device: torch.device) -> Dict[str, Any]:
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
            print(f"[E1 WARN] Could not load {dname}: {e}", flush=True)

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
    print(f"[E1 SWE] Loaded N={n} unique SWE-bench issues | Gold-symbol-in-issue ceiling={ceiling_pct:.2f}%", flush=True)

    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    hm_wiki = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    raw_128_all: List[torch.Tensor] = []
    csl_all: List[List[Tuple[int, int]]] = []
    with torch.inference_mode():
        for i, r in enumerate(rows):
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
                    p_tidx.append(ti); p_csl.append((max(0, cs - p_cs), min(len(iss), ce - p_cs)))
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

            r128 = torch.cat([cap[l] for l in full_indices], dim=0)
            r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            raw_128_all.append(r128.to(torch.float16))
            csl_all.append(p_csl)

    dec_prompts = [f"GitHub Issue:\n{r['issue']}\n\nList the top 8 files, classes, or function names that must change (comma-separated, most likely first):\nAnswer:" for r in rows]
    dec_texts, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, dec_prompts, model_id, device, batch_size=16, max_new_tokens=48)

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
            x_tr.append(raw_128_all[i].T.float())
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
            r128 = raw_128_all[i].float()
            a_wiki = apply_head_logistic_np(r128, hm_wiki)
            a_avg = r128.mean(dim=0).numpy()
            r_sh = raw_128_all[(i + 1) % n].float()
            a_sh_raw = apply_head_logistic_np(r_sh, hm_wiki)
            a_sh = np.resize(a_sh_raw, len(csl_all[i]))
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
                a_refit = apply_head_logistic_np(r128, hm_code400)
                pairs_eval.append(("code400_refit", _top_ids_from_1d(i, a_refit)))
            for aname, cand in pairs_eval:
                arms_hit3[aname].append(int(bool(set(cand[:3]) & gs)))
                arms_hit8[aname].append(int(bool(set(cand[:8]) & gs)))

        res_sub = {
            "n": len(idxs),
            "ceiling_in_issue_pct": round(100.0 * float(np.mean([in_issue_flags[i] for i in idxs])), 2),
            "hit_at_3_pct": {k: round(100.0 * float(np.mean(v)), 2) for k, v in arms_hit3.items()},
            "hit_at_8_pct": {k: round(100.0 * float(np.mean(v)), 2) for k, v in arms_hit8.items()},
            "tango_wiki_vs_tfidf_hit3": paired_binary_noninferiority(arms_hit3["tfidf"], arms_hit3["wiki_weights_no_refit"], margin_pp=0.0),
        }
        if include_refit:
            res_sub["tango_refit_vs_tfidf_hit3"] = paired_binary_noninferiority(arms_hit3["tfidf"], arms_hit3["code400_refit"], margin_pp=0.0)
        return res_sub

    all_sc = _score_subset(list(range(n)), include_refit=False, df_use=df_cnt_all, n_df=n)
    ho_sc = _score_subset(list(range(400, n)), include_refit=True, df_use=df_cnt_tr, n_df=min(400, n)) if n > 400 else all_sc
    print(f"[E1 ALL N={n}] ceiling={all_sc['ceiling_in_issue_pct']}% | hit@3={all_sc['hit_at_3_pct']}", flush=True)
    print(f"[E1 HELD-OUT] ceiling={ho_sc['ceiling_in_issue_pct']}% | hit@3={ho_sc['hit_at_3_pct']}", flush=True)

    res = {"experiment": "E1_SWE_Issue_to_Symbol_4B", "all_issues": all_sc, "heldout_after_400": ho_sc, "elapsed_s": round(time.time() - t0, 1)}
    (RESULTS_P2 / "exp_e1_swe_issue_to_symbol.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


@torch.inference_mode()
def run_e4_answer_support_read(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    p0_p = CACHE_P2 / "pass0_qwen35_4b_2wiki.pt"
    p0 = torch.load(p0_p, map_location="cpu", weights_only=False)
    cell = load_dataset_cell("2wiki")
    meta, bp, p1_all = cell["meta"][:500], cell["bp"], cell["p1_all"][:500]
    n = len(meta)

    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    y_wrong: List[int] = []
    em_1str: List[int] = []
    em_gq4: List[int] = []
    min_margins: List[float] = []
    feats_ans_attn: List[np.ndarray] = []
    feats_ans_resid: List[np.ndarray] = []
    check_prompts: List[str] = []
    verify_ms_list: List[float] = []

    for i in range(n):
        q = str(meta[i]["question"])
        p1 = p1_all[i]
        p2 = p0["eval_ada8_p2_picks"][i]
        pred = p0["eval_ada8_preds"][i]
        em1 = int(p0["eval_ada8_em_hits"][i])
        em2 = int(p0["eval_gq4_em_hits"][i])
        em_1str.append(em1)
        em_gq4.append(em2)
        y_wrong.append(1 - em1)
        min_margins.append(float(p0["eval_ada8_min_margins"][i]))

        ctx_txts = [bp[j] for j in (list(p1) + list(p2))]
        ctx_str = "\n".join(f"[{k+1}] {t}" for k, t in enumerate(ctx_txts))
        check_prompts.append(
            f"Reference passages:\n{ctx_str}\n\nQuestion: {q}\nProposed Answer: {pred}\n"
            f"Is the proposed answer directly supported by the passages? Reply only Yes or No."
        )

        pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n"
        full_s = pre + ctx_str + f"\n\nQuestion: {q}\nAnswer: {pred}"
        p_cs, p_ce = len(pre), len(pre) + len(ctx_str)
        a_cs = p_ce + len(f"\n\nQuestion: {q}\nAnswer: ")
        enc = tok(full_s, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        p_tidx, a_tidx = [], []
        for ti, (cs, ce) in enumerate(offs):
            if ce <= cs:
                continue
            if ce > p_cs and cs < p_ce:
                p_tidx.append(ti)
            elif ce > a_cs:
                a_tidx.append(ti)
        if not a_tidx:
            a_tidx = [len(ids) - 1]
        rs, re_ = a_tidx[0], a_tidx[-1] + 1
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
                probs = F.softmax(logits, dim=-1)[:, :, p_idx_t]
                cap[l_idx] = torch.cat([probs.sum(dim=-1).mean(dim=-1), probs.max(dim=-1).values.mean(dim=-1)], dim=0).detach().cpu()
                return out_f
            return _w

        if i < 50:
            torch.cuda.synchronize(device)
            t_v0 = time.perf_counter()
        for l_idx, mod in full_layers:
            orig_f[l_idx] = mod.forward
            mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
        out_m = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
        for l_idx, mod in full_layers:
            mod.forward = orig_f[l_idx]
        if i < 50:
            torch.cuda.synchronize(device)
            verify_ms_list.append(1000.0 * (time.perf_counter() - t_v0))

        feats_ans_attn.append(torch.cat([cap[l] for l in full_indices], dim=0).float().numpy())
        feats_ans_resid.append(out_m.last_hidden_state[0, -1].detach().float().cpu().numpy())

    chk_wrong_score = -_score_yes_no_logit_diff(model, tok, check_prompts, model_id, device, batch_size=24)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    yw = np.array(y_wrong, dtype=np.int64)
    y1 = np.array(em_1str, dtype=np.int64)
    y2 = np.array(em_gq4, dtype=np.int64)
    X_att = np.vstack(feats_ans_attn)
    X_res = np.vstack(feats_ans_resid)
    X_sup_only = np.hstack([X_att, X_res])
    X_comb = np.hstack([X_att, X_res, np.array(min_margins)[:, None]])

    oof_att, auc_att = _cv_l2_ridge_oof(X_att, yw, n_folds=5)
    oof_res, auc_res = _cv_l2_ridge_oof(X_res, yw, n_folds=5)
    oof_sup, auc_sup = _cv_l2_ridge_oof(X_sup_only, yw, n_folds=5)
    oof_comb, auc_comb = _cv_l2_ridge_oof(X_comb, yw, n_folds=5)
    auc_tokprob = compute_auroc(yw, -np.array(min_margins))
    auc_selfchk = compute_auroc(yw, chk_wrong_score)

    mean_verify_ms = float(np.mean(verify_ms_list)) if verify_ms_list else 25.0
    repair_curve = {}
    ord_flag = np.argsort(oof_comb)[::-1]
    base_em = float(y1.mean())
    for frac in (0.1, 0.2, 0.3, 0.5):
        k = int(round(frac * n))
        use2 = np.zeros(n, dtype=bool)
        use2[ord_flag[:k]] = True
        em_new = float(np.where(use2, y2, y1).mean())
        extra_ms = mean_verify_ms + frac * 209.8
        gain_pp = 100.0 * (em_new - base_em)
        repair_curve[f"flag_{int(100*frac)}pct"] = {
            "em_pct": round(100.0 * em_new, 2),
            "em_gain_pp": round(gain_pp, 2),
            "extra_ms_per_q": round(extra_ms, 1),
            "em_pp_per_100ms": round(100.0 * gain_pp / max(1.0, extra_ms), 2),
        }

    res = {
        "experiment": "E4_Answer_Support_Read_4B_2Wiki500",
        "n": n,
        "base_1stream_em_pct": round(100.0 * base_em, 2),
        "mean_verify_pass_ms": round(mean_verify_ms, 1),
        "auroc_predict_wrong": {
            "min_token_margin": auc_tokprob,
            "decoded_yes_no_selfcheck": auc_selfchk,
            "answer_to_passage_attn": auc_att,
            "answer_final_resid": auc_res,
            "support_branch_only_attn_resid": auc_sup,
            "combined_with_margin": auc_comb,
        },
        "selective_repair_curve": repair_curve,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[E4 DONE] AUROC={res['auroc_predict_wrong']} | Repair={repair_curve}", flush=True)
    (RESULTS_P2 / "exp_e4_answer_support.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["d2", "e1", "e4"], choices=["d2", "e1", "e4"])
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    ensure_dirs()
    device = torch.device(args.device)
    if "d2" in args.tasks:
        run_d2_sufficiency(device)
    if "e1" in args.tasks:
        run_e1_swe_issue_to_symbol(device)
    if "e4" in args.tasks:
        run_e4_answer_support_read(device)


if __name__ == "__main__":
    main()
