from __future__ import annotations

import argparse
import gc
import json
import math
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from scry.frozen_study.retrieval.prompts import FEWSHOT_D2B, build_qa_prompt, compute_em_and_f1
from scry.frozen_study.prefill.probes import apply_head_logistic_np, fit_head_logistic
from scry.frozen_study.retrieval.adasparse import extract_adasparse_kept as _extract_adasparse_kept, terms_from_kept as _terms_from_kept
from scry.frozen_study.retrieval.bm25 import search_bm25_topL_scores
from scry.frozen_study.retrieval.bm25 import FastSparseBM25
from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi
from scry.frozen_study.retrieval.prompts import score_arm_multi
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts
from scry.frozen_study.experiments.common import (
    CACHE_P2,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    apply_head_model_any,
    batched_greedy_decode_with_margin,
    compute_gdn_exact_q_to_p_weights,
    ensure_dirs,
    extract_gdn_qkvgb_from_module,
    get_qwen35_layers,
    load_dataset_cell,
    load_qwen35_model,
)
from scry.frozen_study.experiments.phase2.exp_batch3_generators_c2_e3_f5_e2 import _encode_bge_m3
from scry.frozen_study.experiments.phase2.exp_batch4_train_g2_g3 import _ToggleLoRALinear, _load_musique_train_items
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority

from scry.frozen_study.config import get_results_dir as _get_results_dir
RESULTS_P3 = _get_results_dir("phase3")


def _load_size_head_model(model_tag: str) -> Dict[str, Any]:
    from scry.frozen_study.config import resolve_weight_path
    p = resolve_weight_path(model_tag, verify_sha256=(model_tag == "qwen35_4b"))
    return torch.load(p, map_location="cpu", weights_only=False)


def _get_ada8_topL_cands(
    model_tag: str,
    cname: str,
    cell: Dict[str, Any],
    hm_attn: Dict[str, Any],
    n: int = 500,
    L: int = 20,
) -> Tuple[List[List[int]], List[int], List[int]]:
    p0 = torch.load(CACHE_P2 / f"pass0_{model_tag}_{cname}.pt", map_location="cpu", weights_only=False)
    meta, bp, bm25, p1_all = cell["meta"][:n], cell["bp"], cell["bm25"], cell["p1_all"][:n]
    cands_all: List[List[int]] = []
    d10_hits, d20_hits = [], []
    for i in range(n):
        q = str(meta[i]["question"])
        pids = p1_all[i]
        ptxts = [bp[pids[0]], bp[pids[1]]]
        g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
        it = p0["items_by_global_idx"][i]
        raw_qm = it["attn_qxp_unnorm"].float().max(dim=1).values
        norm_qm = raw_qm / raw_qm.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        a_1d = apply_head_model_any(norm_qm, hm_attn)
        l1 = it["l1"]
        kept, _, _ = _extract_adasparse_kept(q, ptxts, [it["cs_p1"], it["cs_p2"]], [a_1d[:l1], a_1d[l1:]], bm25, k_max=8)
        res_ada = search_bm25_topL_scores(bm25, _terms_from_kept(q, kept, beta=6.0), L=max(L, 25), exclude=pids)
        ids_r = [d for d, _ in res_ada[:L]]
        cands_all.append(ids_r)
        u10 = set(pids) | set(ids_r[:10])
        u20 = set(pids) | set(ids_r[:20])
        d10_hits.append(int((g1 in u10) and (g2 in u10)))
        d20_hits.append(int((g1 in u20) and (g2 in u20)))
    return cands_all, d10_hits, d20_hits


def _build_b2_branch_prompt(
    user_hdr: str,
    p1_txts: Sequence[str],
    cand_txts: Sequence[str],
    q: str,
    snip_words: int = 52,
) -> Tuple[str, List[Tuple[int, int]], int]:
    pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] {p1_txts[0]}\n[2] {p1_txts[1]}\nCandidate passages:"
    full_str = pre
    cand_char_ranges: List[Tuple[int, int]] = []
    for ci, txt_c in enumerate(cand_txts, start=1):
        snip = " ".join(txt_c.split()[:snip_words])
        hdr = f"\n(C{ci}) "
        st = len(full_str) + len(hdr)
        full_str += hdr + snip
        cand_char_ranges.append((st, len(full_str)))
    q_cs = len(full_str) + len("\n\nQuestion: ")
    full_str += f"\n\nQuestion: {q}"
    return full_str, cand_char_ranges, q_cs


@torch.inference_mode()
def run_controls_4b(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    hm_4b = _load_size_head_model("qwen35_4b")
    out_cells: Dict[str, Any] = {}

    cell_cache: Dict[str, Any] = {}
    bge_picks_by_cell: Dict[str, Dict[str, List[List[int]]]] = {}
    bge_ms_by_cell: Dict[str, Dict[str, float]] = {}

    from transformers import AutoModel, AutoTokenizer
    from scry.frozen_study.config import is_offline_mode, resolve_model_id
    bge_id = resolve_model_id("bge_m3")
    bge_tok = AutoTokenizer.from_pretrained(bge_id, local_files_only=is_offline_mode())
    bge_mod = AutoModel.from_pretrained(bge_id, local_files_only=is_offline_mode(), dtype=torch.bfloat16).to(device).eval()

    def _bge_enc(texts: Sequence[str], bs: int = 128) -> np.ndarray:
        embs = []
        for s in range(0, len(texts), bs):
            enc = bge_tok(list(texts[s : s + bs]), padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            out = bge_mod(**enc).last_hidden_state[:, 0]
            out = F.normalize(out.float(), dim=-1)
            embs.append(out.cpu().numpy())
        return np.vstack(embs)

    for cname in ("2wiki", "hotpotqa"):
        cell = load_dataset_cell(cname)
        n = 500
        cands20, d10_h, d20_h = _get_ada8_topL_cands("qwen35_4b", cname, cell, hm_4b, n=n, L=20)
        cell_cache[cname] = (cell, cands20, d10_h, d20_h)
        meta, bp, p1_all = cell["meta"][:n], cell["bp"], cell["p1_all"][:n]

        q_only_txts = [str(meta[i]["question"]) for i in range(n)]
        q_ctx_txts = [
            f"{meta[i]['question']} {' '.join(bp[p1_all[i][0]].split()[:40])} {' '.join(bp[p1_all[i][1]].split()[:40])}"
            for i in range(n)
        ]
        all_c_txts: List[str] = []
        c_slices: List[Tuple[int, int]] = []
        for i in range(n):
            st = len(all_c_txts)
            for cid in cands20[i]:
                all_c_txts.append(" ".join(bp[cid].split()[:52]))
            c_slices.append((st, len(all_c_txts)))

        torch.cuda.synchronize(device)
        tb0 = time.perf_counter()
        emb_q = _bge_enc(q_only_txts, bs=128)
        emb_c = _bge_enc(all_c_txts, bs=128)
        torch.cuda.synchronize(device)
        total_bge_ms = 1000.0 * (time.perf_counter() - tb0)
        emb_qc = _bge_enc(q_ctx_txts, bs=128)

        picks_d: Dict[str, List[List[int]]] = {
            "bge_qonly_d10": [],
            "bge_qonly_d20": [],
            "bge_qplusp1_d10": [],
            "bge_qplusp1_d20": [],
        }
        for i in range(n):
            cids = cands20[i]
            st, en = c_slices[i]
            ec = emb_c[st:en]
            if len(cids) < 2:
                fb = cids[:2]
                for k in picks_d:
                    picks_d[k].append(fb)
                continue
            for tag_q, eq in (("bge_qonly", emb_q[i]), ("bge_qplusp1", emb_qc[i])):
                sims = ec @ eq
                for dep in (10, 20):
                    s_sub = sims[: min(dep, len(cids))]
                    ord_c = np.argsort(s_sub)[::-1][:2]
                    picks_d[f"{tag_q}_d{dep}"].append([cids[int(k)] for k in ord_c])

        bge_picks_by_cell[cname] = picks_d
        bge_ms_by_cell[cname] = {"avg_batched_ms_per_q_d20": round(total_bge_ms / float(n), 2)}

    del bge_mod, bge_tok
    gc.collect()
    torch.cuda.empty_cache()

    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    for cname in ("2wiki", "hotpotqa"):
        cell, cands20, d10_h, d20_h = cell_cache[cname]
        n = 500
        meta, bp, p1_all = cell["meta"][:n], cell["bp"], cell["p1_all"][:n]
        or_d = extract_oracle_additions_multi(meta, bp, p1_all)

        arms_out: Dict[str, Any] = {}
        for aname, p2_list in bge_picks_by_cell[cname].items():
            sc = score_arm_multi(meta, p1_all, p2_list, [aname] * n, or_d["mention_in_p1"])
            qa_prompts = [build_qa_prompt("D2b", str(meta[i]["question"]), [bp[j] for j in (p1_all[i] + p2_list[i])]) for i in range(n)]
            preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=24, max_new_tokens=20)
            em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
            arms_out[aname] = {
                "chain_full_pct": sc["chain_full_pct"],
                "e2e_em_pct": round(100.0 * float(np.mean(em_h)), 2),
                "chain_hits": sc["chain_hits"],
                "em_hits": em_h,
            }

        for k_stuff in (2, 4, 10):
            qa_prompts = [build_qa_prompt("D2b", str(meta[i]["question"]), [bp[j] for j in (p1_all[i] + cands20[i][:k_stuff])]) for i in range(n)]
            bs = 24 if k_stuff <= 4 else 12
            preds, ptoks, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=bs, max_new_tokens=20)
            em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
            ch_h = [
                int((int(meta[i]["gold_bank_pair"][0]) in (set(p1_all[i]) | set(cands20[i][:k_stuff]))) and
                    (int(meta[i]["gold_bank_pair"][1]) in (set(p1_all[i]) | set(cands20[i][:k_stuff]))))
                for i in range(n)
            ]
            arms_out[f"incontext_p1_plus_top{k_stuff}"] = {
                "n_passages_total": 2 + k_stuff,
                "mean_prompt_toks": round(float(np.mean(ptoks)), 1),
                "chain_in_ctx_pct": round(100.0 * float(np.mean(ch_h)), 2),
                "e2e_em_pct": round(100.0 * float(np.mean(em_h)), 2),
                "em_hits": em_h,
            }

        out_cells[cname] = {
            "ceiling_d10_pct": round(100.0 * float(np.mean(d10_h)), 2),
            "ceiling_d20_pct": round(100.0 * float(np.mean(d20_h)), 2),
            "bge_timing": bge_ms_by_cell[cname],
            "arms": arms_out,
        }
        print(
            f"[B2 CONTROLS 4B {cname:8s}] BGE_q(d10/d20)={arms_out['bge_qonly_d10']['chain_full_pct']:.1f}%/{arms_out['bge_qonly_d10']['e2e_em_pct']:.1f}EM | "
            f"{arms_out['bge_qonly_d20']['chain_full_pct']:.1f}%/{arms_out['bge_qonly_d20']['e2e_em_pct']:.1f}EM | "
            f"BGE_qp1(d10/d20)={arms_out['bge_qplusp1_d10']['chain_full_pct']:.1f}%/{arms_out['bge_qplusp1_d10']['e2e_em_pct']:.1f}EM | "
            f"{arms_out['bge_qplusp1_d20']['chain_full_pct']:.1f}%/{arms_out['bge_qplusp1_d20']['e2e_em_pct']:.1f}EM | "
            f"InCtx EM(top2/4/10)={arms_out['incontext_p1_plus_top2']['e2e_em_pct']:.1f}% / {arms_out['incontext_p1_plus_top4']['e2e_em_pct']:.1f}% / {arms_out['incontext_p1_plus_top10']['e2e_em_pct']:.1f}%",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"experiment": "P3_B2_Controls_4B_BGEM3_and_InContext", "cells": out_cells, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_b2_controls_4b.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


@torch.inference_mode()
def run_depth20_4b(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    hm_4b = _load_size_head_model("qwen35_4b")
    hm_w_np = hm_4b["w"].numpy().astype(np.float32)
    hm_mu_np = hm_4b["mean"].numpy().astype(np.float32)
    hm_sd_np = np.maximum(hm_4b["std"].numpy().astype(np.float32), 1e-6)
    hm_b_val = float(hm_4b["b"])
    hm_use_log = bool(hm_4b.get("use_log", True))

    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)
    p2_b2 = json.loads((RESULTS_P2 / "exp_b2_second_read.json").read_text(encoding="utf-8"))

    out_cells: Dict[str, Any] = {}
    for cname in ("2wiki", "hotpotqa"):
        cell = load_dataset_cell(cname)
        n = 500
        meta, bp, bm25, p1_all = cell["meta"][:n], cell["bp"], cell["bm25"], cell["p1_all"][:n]
        or_d = extract_oracle_additions_multi(meta, bp, p1_all)
        cands20, d10_h, d20_h = _get_ada8_topL_cands("qwen35_4b", cname, cell, hm_4b, n=n, L=20)

        p2_by_agg: Dict[str, List[List[int]]] = {k: [] for k in ("bm25_top2", "sum", "mean", "max", "logsumexp", "shuffled_sum")}
        ms_list: List[float] = []
        tok_list: List[int] = []
        rng_shuf = np.random.default_rng(777)

        for i in range(n):
            q = str(meta[i]["question"])
            pids = p1_all[i]
            cids = cands20[i]
            if len(cids) < 2:
                fb = bm25.search_text_topk(q, k=2, exclude=pids)
                for k in p2_by_agg:
                    p2_by_agg[k].append(fb)
                continue

            full_str, cand_char_ranges, q_cs = _build_b2_branch_prompt(
                user_hdr, [bp[pids[0]], bp[pids[1]]], [bp[c] for c in cids], q, snip_words=52
            )
            enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            tok_list.append(len(ids))
            cand_tidx: List[List[int]] = [[] for _ in cids]
            q_tidx: List[int] = []
            for ti, (cs, ce) in enumerate(offs):
                if ce <= cs:
                    continue
                if ce > q_cs:
                    q_tidx.append(ti)
                else:
                    for ci, (cst, cen) in enumerate(cand_char_ranges):
                        if ce > cst and cs < cen:
                            cand_tidx[ci].append(ti)
                            break
            if not q_tidx:
                q_tidx = [len(ids) - 1]
            qs_r, qe_r = q_tidx[0], q_tidx[-1] + 1
            flat_c_tidx = [t for sub in cand_tidx for t in sub]
            p_idx_t = torch.tensor(flat_c_tidx, dtype=torch.long, device=device)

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
                    logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(qs_r, qe_r, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(q_len, device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                    return out_f
                return _w

            if i < 50:
                torch.cuda.synchronize(device)
                t_i0 = time.perf_counter()
            for l_idx, mod in full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_f[l_idx]), mod)
            _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_f[l_idx]
            if i < 50:
                torch.cuda.synchronize(device)
                ms_list.append(1000.0 * (time.perf_counter() - t_i0))

            r128 = torch.cat([cap[l] for l in full_indices], dim=0)
            r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            a_flat = apply_head_logistic_np(r128, hm_4b)
            x_np = r128.T.numpy().astype(np.float32)
            if hm_use_log:
                x_np = np.log(np.clip(x_np, 1e-7, None))
            lin_flat = ((x_np - hm_mu_np) / hm_sd_np) @ hm_w_np + hm_b_val
            a_shuf = rng_shuf.permutation(a_flat)

            pos = 0
            sc_sum, sc_mean, sc_max, sc_lse, sc_shuf = [], [], [], [], []
            for sub in cand_tidx:
                sl = a_flat[pos : pos + len(sub)]
                sl_lin = lin_flat[pos : pos + len(sub)]
                sl_sh = a_shuf[pos : pos + len(sub)]
                pos += len(sub)
                if len(sl) == 0:
                    sc_sum.append(0.0); sc_mean.append(0.0); sc_max.append(0.0); sc_lse.append(-1e9); sc_shuf.append(0.0)
                else:
                    sc_sum.append(float(sl.sum()))
                    sc_mean.append(float(sl.mean()))
                    sc_max.append(float(sl.max()))
                    m_lg = float(sl_lin.max())
                    sc_lse.append(m_lg + float(np.log(np.exp(sl_lin - m_lg).sum())))
                    sc_shuf.append(float(sl_sh.sum()))

            p2_by_agg["bm25_top2"].append(cids[:2])
            for agg_k, vals in (("sum", sc_sum), ("mean", sc_mean), ("max", sc_max), ("logsumexp", sc_lse), ("shuffled_sum", sc_shuf)):
                ord_c = np.argsort(vals)[::-1][:2]
                p2_by_agg[agg_k].append([cids[int(k)] for k in ord_c])

        scored = {k: score_arm_multi(meta, p1_all, p2_by_agg[k], [k] * n, or_d["mention_in_p1"]) for k in p2_by_agg}
        for k in p2_by_agg:
            scored[k]["p2_picks"] = p2_by_agg[k]
        for em_k in ("bm25_top2", "sum", "logsumexp"):
            qa_prompts = [build_qa_prompt("D2b", str(meta[i]["question"]), [bp[j] for j in (p1_all[i] + p2_by_agg[em_k][i])]) for i in range(n)]
            preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=24, max_new_tokens=20)
            em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
            scored[em_k]["e2e_em_pct"] = round(100.0 * float(np.mean(em_h)), 2)
            scored[em_k]["em_hits"] = em_h

        d10_sum = p2_b2["cells"][cname]["rerank_ada8_top10"]["arms"]["sum"]
        tango = {
            "d20_sum_vs_bm25_chain": paired_binary_noninferiority(scored["bm25_top2"]["chain_hits"], scored["sum"]["chain_hits"], margin_pp=0.0),
            "d20_sum_vs_bm25_em": paired_binary_noninferiority(scored["bm25_top2"]["em_hits"], scored["sum"]["em_hits"], margin_pp=0.0),
            "d20_sum_vs_d10_sum_chain": paired_binary_noninferiority(d10_sum["chain_hits"], scored["sum"]["chain_hits"], margin_pp=0.0),
            "d20_sum_vs_d10_sum_em": paired_binary_noninferiority(d10_sum["em_hits"], scored["sum"]["em_hits"], margin_pp=0.0),
        }
        out_cells[cname] = {
            "ceiling_d20_pct": round(100.0 * float(np.mean(d20_h)), 2),
            "d10_sum_ref": {"chain_full_pct": d10_sum["chain_full_pct"], "e2e_em_pct": d10_sum["e2e_em_pct"]},
            "arms": scored,
            "tango": tango,
            "mean_branch_ms": round(float(np.mean(ms_list)), 1),
            "mean_branch_toks": round(float(np.mean(tok_list)), 1),
        }
        print(
            f"[B2 DEPTH20 4B {cname:8s}] ceil={out_cells[cname]['ceiling_d20_pct']:.1f}% | bm25={scored['bm25_top2']['chain_full_pct']:.1f}%/{scored['bm25_top2']['e2e_em_pct']:.1f}EM | "
            f"d10_sum={d10_sum['chain_full_pct']:.1f}%/{d10_sum['e2e_em_pct']:.1f}EM | "
            f"d20_sum={scored['sum']['chain_full_pct']:.1f}%/{scored['sum']['e2e_em_pct']:.1f}EM "
            f"(vs d10: ch={tango['d20_sum_vs_d10_sum_chain']['diff_pp']:+.2f} em={tango['d20_sum_vs_d10_sum_em']['diff_pp']:+.2f}) | "
            f"shuf={scored['shuffled_sum']['chain_full_pct']:.1f}% | toks={np.mean(tok_list):.0f}",
            flush=True,
        )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"experiment": "P3_B2_Depth20_4B", "cells": out_cells, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_b2_depth20_4b.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_small_gdn_b2(device: torch.device, sizes: Sequence[str] = ("qwen35_0.8b", "qwen35_2b")) -> Dict[str, Any]:
    t0 = time.time()
    cells_loaded = {c: load_dataset_cell(c) for c in ("2wiki", "hotpotqa")}
    by_size: Dict[str, Any] = {}

    for mtag in sizes:
        ts = time.time()
        tr = torch.load(CACHE_P2 / f"train400_features_{mtag}.pt", map_location="cpu", weights_only=False)
        x_a = [x.float() for x in tr["x_attn"]]
        x_g = [x.float() for x in tr["x_gdn"]]
        x_both = [torch.cat([a, g], dim=-1) for a, g in zip(x_a, x_g)]
        y_tr = tr["y"]
        hm_a = _load_size_head_model(mtag)
        wd_g = 0.20 if x_g[0].shape[-1] > 400 else 0.10
        hm_both = fit_head_logistic(x_both, y_tr, l2_wd=wd_g, use_log=True, device=torch.device("cpu"))
        hm_gdn = fit_head_logistic(x_g, y_tr, l2_wd=wd_g, use_log=True, device=torch.device("cpu"))

        model, tok, model_id = load_qwen35_model(mtag, device)
        full_layers, gdn_layers = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        gdn_indices = [i for i, _ in gdn_layers]
        user_hdr, _, _ = _get_chat_parts(tok, model_id)

        m_cells: Dict[str, Any] = {}
        with torch.inference_mode():
            for cname in ("2wiki", "hotpotqa"):
                cell = cells_loaded[cname]
                n = 500
                meta, bp, bm25, p1_all = cell["meta"][:n], cell["bp"], cell["bm25"], cell["p1_all"][:n]
                or_d = extract_oracle_additions_multi(meta, bp, p1_all)
                cands20, d10_h, d20_h = _get_ada8_topL_cands(mtag, cname, cell, hm_a, n=n, L=20)

                dep_results: Dict[str, Any] = {}
                for dep in (10, 20):
                    p2_arms: Dict[str, List[List[int]]] = {k: [] for k in ("bm25_top2", "attn_only", "gdn_only", "attn_plus_gdn", "shuffled")}
                    rng_s = np.random.default_rng(777 + dep)

                    for i in range(n):
                        q = str(meta[i]["question"])
                        pids = p1_all[i]
                        cids = cands20[i][:dep]
                        if len(cids) < 2:
                            fb = bm25.search_text_topk(q, k=2, exclude=pids)
                            for k in p2_arms:
                                p2_arms[k].append(fb)
                            continue

                        full_str, cand_char_ranges, q_cs = _build_b2_branch_prompt(
                            user_hdr, [bp[pids[0]], bp[pids[1]]], [bp[c] for c in cids], q, snip_words=52
                        )
                        enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
                        ids, offs = enc["input_ids"], enc["offset_mapping"]
                        cand_tidx: List[List[int]] = [[] for _ in cids]
                        q_tidx: List[int] = []
                        for ti, (cs, ce) in enumerate(offs):
                            if ce <= cs:
                                continue
                            if ce > q_cs:
                                q_tidx.append(ti)
                            else:
                                for ci, (cst, cen) in enumerate(cand_char_ranges):
                                    if ce > cst and cs < cen:
                                        cand_tidx[ci].append(ti)
                                        break
                        if not q_tidx:
                            q_tidx = [len(ids) - 1]
                        qs_r, qe_r = q_tidx[0], q_tidx[-1] + 1
                        flat_c_tidx = [t for sub in cand_tidx for t in sub]
                        p_idx_t = torch.tensor(flat_c_tidx, dtype=torch.long, device=device)

                        cap_a: Dict[int, torch.Tensor] = {}
                        cap_g: Dict[int, torch.Tensor] = {}
                        orig_f = {}

                        def _mw_a(l_idx: int, orig_fn: Any):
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
                                logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                                q_abs = torch.arange(qs_r, qe_r, device=logits.device).unsqueeze(1)
                                k_abs = torch.arange(q_len, device=logits.device).unsqueeze(0)
                                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                                cap_a[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                                return out_f
                            return _w

                        def _mw_g(l_idx: int, orig_fn: Any):
                            def _w(self_gdn, hidden_states, cache=None, attention_mask=None, **kwargs):
                                out_g = orig_fn(hidden_states, cache=cache, attention_mask=attention_mask, **kwargs)
                                q_g, k_g, v_g, g_g, b_g = extract_gdn_qkvgb_from_module(self_gdn, hidden_states)
                                c_w, v_n = compute_gdn_exact_q_to_p_weights(q_g, k_g, v_g, g_g, b_g, list(range(qs_r, qe_r)), p_indices=p_idx_t)
                                e_g = (c_w.abs() * v_n.unsqueeze(1)).max(dim=1).values
                                e_g = e_g / e_g.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                                cap_g[l_idx] = e_g.detach().cpu()
                                return out_g
                            return _w

                        for l_idx, mod in full_layers:
                            orig_f[l_idx] = mod.forward
                            mod.forward = types.MethodType(_mw_a(l_idx, orig_f[l_idx]), mod)
                        for l_idx, mod in gdn_layers:
                            orig_f[l_idx] = mod.forward
                            mod.forward = types.MethodType(_mw_g(l_idx, orig_f[l_idx]), mod)
                        _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
                        for l_idx, mod in full_layers:
                            mod.forward = orig_f[l_idx]
                        for l_idx, mod in gdn_layers:
                            mod.forward = orig_f[l_idx]

                        ra = torch.cat([cap_a[l] for l in full_indices], dim=0).float()
                        ra = ra / ra.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                        rg = torch.cat([cap_g[l] for l in gdn_indices], dim=0).float()
                        rb = torch.cat([ra, rg], dim=0)

                        s_a = apply_head_model_any(ra, hm_a)
                        s_g = apply_head_model_any(rg, hm_gdn)
                        s_b = apply_head_model_any(rb, hm_both)
                        s_sh = rng_s.permutation(s_b)

                        p2_arms["bm25_top2"].append(cids[:2])
                        for kname, s_flat in (("attn_only", s_a), ("gdn_only", s_g), ("attn_plus_gdn", s_b), ("shuffled", s_sh)):
                            pos = 0
                            c_sc = []
                            for sub in cand_tidx:
                                sl = s_flat[pos : pos + len(sub)]
                                pos += len(sub)
                                c_sc.append(float(sl.sum()) if len(sl) else 0.0)
                            ord_c = np.argsort(c_sc)[::-1][:2]
                            p2_arms[kname].append([cids[int(k)] for k in ord_c])

                    scored = {k: score_arm_multi(meta, p1_all, p2_arms[k], [k] * n, or_d["mention_in_p1"]) for k in p2_arms}
                    for em_k in ("bm25_top2", "attn_only", "attn_plus_gdn"):
                        qa_prompts = [build_qa_prompt("D2b", str(meta[i]["question"]), [bp[j] for j in (p1_all[i] + p2_arms[em_k][i])]) for i in range(n)]
                        preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=32, max_new_tokens=20)
                        em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
                        scored[em_k]["e2e_em_pct"] = round(100.0 * float(np.mean(em_h)), 2)
                        scored[em_k]["em_hits"] = em_h

                    tango = {
                        "attn_vs_bm25_chain": paired_binary_noninferiority(scored["bm25_top2"]["chain_hits"], scored["attn_only"]["chain_hits"], margin_pp=0.0),
                        "both_vs_bm25_chain": paired_binary_noninferiority(scored["bm25_top2"]["chain_hits"], scored["attn_plus_gdn"]["chain_hits"], margin_pp=0.0),
                        "both_vs_attn_chain": paired_binary_noninferiority(scored["attn_only"]["chain_hits"], scored["attn_plus_gdn"]["chain_hits"], margin_pp=0.0),
                        "both_vs_bm25_em": paired_binary_noninferiority(scored["bm25_top2"]["em_hits"], scored["attn_plus_gdn"]["em_hits"], margin_pp=0.0),
                    }
                    dep_results[f"depth_{dep}"] = {
                        "ceiling_pct": round(100.0 * float(np.mean(d10_h if dep == 10 else d20_h)), 2),
                        "arms": {k: {"chain_full_pct": v["chain_full_pct"], "e2e_em_pct": v.get("e2e_em_pct")} for k, v in scored.items()},
                        "tango": tango,
                    }
                    print(
                        f"[B2 SMALL {mtag:11s} {cname:8s} d={dep}] ceil={dep_results[f'depth_{dep}']['ceiling_pct']:.1f}% | "
                        f"bm25={scored['bm25_top2']['chain_full_pct']:.1f}%/{scored['bm25_top2']['e2e_em_pct']:.1f}EM | "
                        f"attn={scored['attn_only']['chain_full_pct']:.1f}%/{scored['attn_only']['e2e_em_pct']:.1f}EM | "
                        f"gdn={scored['gdn_only']['chain_full_pct']:.1f}% | "
                        f"both={scored['attn_plus_gdn']['chain_full_pct']:.1f}%/{scored['attn_plus_gdn']['e2e_em_pct']:.1f}EM "
                        f"(both-attn={tango['both_vs_attn_chain']['diff_pp']:+.2f} {tango['both_vs_attn_chain']['tango_95_ci_pp']})",
                        flush=True,
                    )
                m_cells[cname] = dep_results

        del model
        gc.collect()
        torch.cuda.empty_cache()
        by_size[mtag] = {"cells": m_cells, "elapsed_s": round(time.time() - ts, 1)}

    res = {"experiment": "P3_B2_SmallModels_GDN_SecondRead", "by_size": by_size, "elapsed_s": round(time.time() - t0, 1)}
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_b2_small_gdn.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def run_g2b_second_read_lora(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    from scry.frozen_study.config import load_hf_dataset as _load_hf_offline
    ds = _load_hf_offline("dgslibisey/MuSiQue")
    rng = np.random.default_rng(2026)
    rerank_items: List[Dict[str, Any]] = []
    for ex in ds["train"]:
        if not ex.get("answerable", True):
            continue
        q_de = ex.get("question_decomposition", [])
        if len(q_de) != 2:
            continue
        pars = ex.get("paragraphs", [])
        if len(pars) < 12:
            continue
        par_map = {int(p.get("idx", j)): p for j, p in enumerate(pars)}
        p1_idx = q_de[0].get("paragraph_support_idx")
        p2_idx = q_de[1].get("paragraph_support_idx")
        if p1_idx is None or p2_idx is None or p1_idx == p2_idx:
            continue
        if int(p1_idx) not in par_map or int(p2_idx) not in par_map:
            continue
        p1_idx, p2_idx = int(p1_idx), int(p2_idx)
        p_texts = {k: f"{p['title']}: {p['paragraph_text']}" for k, p in par_map.items()}
        dist_idxs = [k for k in par_map.keys() if k not in (p1_idx, p2_idx)]
        if len(dist_idxs) < 10:
            continue
        rng.shuffle(dist_idxs)
        p1_pair = [p_texts[p1_idx], p_texts[dist_idxs[0]]]
        if rng.random() < 0.5:
            p1_pair = p1_pair[::-1]
        cand_pool = [p_texts[p2_idx]] + [p_texts[j] for j in dist_idxs[1:10]]
        perm = rng.permutation(len(cand_pool))
        cands_shuf = [cand_pool[int(k)] for k in perm]
        gold_c = int(np.where(perm == 0)[0][0])
        rerank_items.append({
            "question": str(ex["question"]),
            "p1_pair": p1_pair,
            "cands": cands_shuf,
            "gold_c": gold_c,
        })
        if len(rerank_items) >= 1350:
            break

    train_pool = rerank_items[:1200]
    val_pool = rerank_items[1200:1350]
    print(f"[G2b 4B] Loaded {len(train_pool)} train + {len(val_pool)} val MuSiQue-train second-read reranking items (10 cands each).", flush=True)

    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    hm_frozen = _load_size_head_model("qwen35_4b")
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    for p in model.parameters():
        p.requires_grad_(False)

    lora_q: Dict[int, _ToggleLoRALinear] = {}
    lora_k: Dict[int, _ToggleLoRALinear] = {}
    trainable_params: List[nn.Parameter] = []
    for l_idx, mod in full_layers:
        lq = _ToggleLoRALinear(mod.q_proj, rank=4, alpha=8.0)
        lk = _ToggleLoRALinear(mod.k_proj, rank=4, alpha=8.0)
        mod.q_proj = lq
        mod.k_proj = lk
        lora_q[l_idx] = lq
        lora_k[l_idx] = lk
        trainable_params.extend([lq.lora_a, lq.lora_b, lk.lora_a, lk.lora_b])

    w_init = torch.tensor(np.asarray(hm_frozen["w"], dtype=np.float32), device=device)
    mu_t = torch.tensor(np.asarray(hm_frozen["mean"], dtype=np.float32), device=device)
    sd_t = torch.tensor(np.asarray(hm_frozen["std"], dtype=np.float32), device=device).clamp(min=1e-6)
    use_log_hm = bool(hm_frozen.get("use_log", True))
    head_w = nn.Parameter(w_init.clone())
    temp_scale = nn.Parameter(torch.tensor(1.0, dtype=torch.float32, device=device))
    trainable_params.extend([head_w, temp_scale])

    def _tokenize_rerank_item(q_str: str, p1_pair: Sequence[str], cands: Sequence[str]) -> Tuple[List[int], List[List[int]], int, int]:
        full_str, cand_char_ranges, q_cs = _build_b2_branch_prompt(user_hdr, p1_pair, cands, q_str, snip_words=52)
        enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        cand_tidx: List[List[int]] = [[] for _ in cands]
        q_tidx: List[int] = []
        for ti, (cs, ce) in enumerate(offs):
            if ce <= cs:
                continue
            if ce > q_cs:
                q_tidx.append(ti)
            else:
                for ci, (cst, cen) in enumerate(cand_char_ranges):
                    if ce > cst and cs < cen:
                        cand_tidx[ci].append(ti)
                        break
        if not q_tidx:
            q_tidx = [len(ids) - 1]
        return ids, cand_tidx, q_tidx[0], q_tidx[-1] + 1

    def _forward_cand_scores(
        ids: List[int],
        cand_tidx: List[List[int]],
        qs_r: int,
        qe_r: int,
        enable_q: bool = True,
        enable_k: bool = True,
        use_grad: bool = True,
        use_frozen_head: bool = False,
    ) -> torch.Tensor:
        flat_c = [t for sub in cand_tidx for t in sub]
        p_idx_t = torch.tensor(flat_c, dtype=torch.long, device=device)

        for m in list(lora_q.values()) + list(lora_k.values()):
            m.enabled = False
        cap_h: Dict[int, Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]] = {}
        orig_f = {}

        def _cap_hook(l_idx: int, orig_fn: Any):
            def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                cap_h[l_idx] = (hidden_states.detach(), (position_embeddings[0].detach(), position_embeddings[1].detach()))
                return orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
            return _w

        try:
            for l_idx, mod in full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_cap_hook(l_idx, orig_f[l_idx]), mod)
            with torch.no_grad():
                _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
        finally:
            for l_idx, mod in full_layers:
                if l_idx in orig_f:
                    mod.forward = orig_f[l_idx]

        for m in lora_q.values():
            m.enabled = enable_q
        for m in lora_k.values():
            m.enabled = enable_k

        ctx = torch.enable_grad() if use_grad else torch.inference_mode()
        with ctx:
            head_blocks = []
            for l_idx, self_attn in full_layers:
                h_in, (cos, sin) = cap_h[l_idx]
                _, seq_l, _ = h_in.shape
                hd = self_attn.head_dim
                q_s, _ = torch.chunk(self_attn.q_proj(h_in).view(*h_in.shape[:-1], -1, hd * 2), 2, dim=-1)
                q_s = self_attn.q_norm(q_s).transpose(1, 2)
                k_s = self_attn.k_norm(self_attn.k_proj(h_in).view(*h_in.shape[:-1], -1, hd)).transpose(1, 2)
                q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                q_abs = torch.arange(qs_r, qe_r, device=logits.device).unsqueeze(1)
                k_abs = torch.arange(seq_l, device=logits.device).unsqueeze(0)
                logits = logits.masked_fill(k_abs > q_abs, -1e9)
                head_blocks.append(F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values)
            r128 = torch.cat(head_blocks, dim=0)
            r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            x = torch.log(r128.T.clamp(min=1e-6)) if use_log_hm else r128.T
            hw = w_init if use_frozen_head else head_w
            t_sc = 1.0 if use_frozen_head else temp_scale.clamp(min=0.1, max=20.0)
            tok_logits = ((x - mu_t) / sd_t) @ hw
            c_scores = []
            pos = 0
            for sub in cand_tidx:
                sl = tok_logits[pos : pos + len(sub)]
                pos += len(sub)
                c_scores.append(torch.logsumexp(sl, dim=0) if len(sub) > 0 else torch.tensor(-1e4, device=device))
            return torch.stack(c_scores) * t_sc

    def _eval_val_pool(enable_q: bool = True, enable_k: bool = True, use_frozen_head: bool = False) -> Tuple[float, float]:
        losses, hits = [], []
        for it in val_pool:
            ids, ct, qs_r, qe_r = _tokenize_rerank_item(it["question"], it["p1_pair"], it["cands"])
            sc = _forward_cand_scores(ids, ct, qs_r, qe_r, enable_q=enable_q, enable_k=enable_k, use_grad=False, use_frozen_head=use_frozen_head)
            losses.append(float(F.cross_entropy(sc.unsqueeze(0), torch.tensor([it["gold_c"]], device=device)).item()))
            hits.append(int(int(sc.argmax().item()) == it["gold_c"]))
        return float(np.mean(losses)), 100.0 * float(np.mean(hits))

    val_loss_0, val_acc_0 = _eval_val_pool(enable_q=False, enable_k=False, use_frozen_head=True)
    print(f"  [G2b VAL step=0 (frozen)] loss={val_loss_0:.4f} | top1_acc={val_acc_0:.2f}%", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=0.01)
    best_val_loss = val_loss_0
    best_state = {i: p.detach().cpu().clone() for i, p in enumerate(trainable_params)}
    val_history = [{"step": 0, "val_loss": round(val_loss_0, 4), "val_top1_pct": round(val_acc_0, 2)}]

    opt.zero_grad(set_to_none=True)
    tr_losses = []
    for step, it in enumerate(train_pool, start=1):
        ids, ct, qs_r, qe_r = _tokenize_rerank_item(it["question"], it["p1_pair"], it["cands"])
        use_k_step = (step % 4 != 0)
        sc = _forward_cand_scores(ids, ct, qs_r, qe_r, enable_q=True, enable_k=use_k_step, use_grad=True, use_frozen_head=False)
        loss = F.cross_entropy(sc.unsqueeze(0), torch.tensor([it["gold_c"]], device=device)) / 4.0
        loss.backward()
        tr_losses.append(float(loss.item() * 4.0))
        if step % 4 == 0 or step == len(train_pool):
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % 300 == 0 or step == len(train_pool):
            vl, va = _eval_val_pool(enable_q=True, enable_k=True, use_frozen_head=False)
            val_history.append({"step": step, "train_loss": round(float(np.mean(tr_losses[-300:])), 4), "val_loss": round(vl, 4), "val_top1_pct": round(va, 2)})
            print(f"  [G2b train step={step:4d}/{len(train_pool)}] tr_loss={np.mean(tr_losses[-300:]):.4f} | val_loss={vl:.4f} | val_top1={va:.2f}%", flush=True)
            if vl < best_val_loss:
                best_val_loss = vl
                best_state = {i: p.detach().cpu().clone() for i, p in enumerate(trainable_params)}

    with torch.no_grad():
        for i, p in enumerate(trainable_params):
            p.copy_(best_state[i].to(device))
    ckpt_p = CACHE_P2 / "g2b_second_read_lora_qwen35_4b.pt"
    torch.save({"best_state": best_state, "val_history": val_history}, ckpt_p)

    eval_out: Dict[str, Any] = {}
    for cname in ("2wiki", "hotpotqa"):
        cell = load_dataset_cell(cname)
        n = 500
        meta, bp, bm25, p1_all = cell["meta"][:n], cell["bp"], cell["bm25"], cell["p1_all"][:n]
        or_d = extract_oracle_additions_multi(meta, bp, p1_all)
        cands20, d10_h, d20_h = _get_ada8_topL_cands("qwen35_4b", cname, cell, hm_frozen, n=n, L=20)
        c_eval: Dict[str, Any] = {}

        for dep in (10, 20):
            picks_by_mode: Dict[str, List[List[int]]] = {"frozen": [], "g2b_qk_lora": [], "g2b_qonly_branch": []}
            for mode in ("frozen", "g2b_qk_lora", "g2b_qonly_branch"):
                eq_m = (mode != "frozen")
                ek_m = (mode == "g2b_qk_lora")
                fh_m = (mode == "frozen")
                for i in range(n):
                    q = str(meta[i]["question"])
                    pids = p1_all[i]
                    cids = cands20[i][:dep]
                    if len(cids) < 2:
                        picks_by_mode[mode].append(bm25.search_text_topk(q, k=2, exclude=pids))
                        continue
                    ids, ct, qs_r, qe_r = _tokenize_rerank_item(q, [bp[pids[0]], bp[pids[1]]], [bp[c] for c in cids])
                    sc = _forward_cand_scores(ids, ct, qs_r, qe_r, enable_q=eq_m, enable_k=ek_m, use_grad=False, use_frozen_head=fh_m).cpu().numpy()
                    ord_c = np.argsort(sc)[::-1][:2]
                    picks_by_mode[mode].append([cids[int(k)] for k in ord_c])

            for m in list(lora_q.values()) + list(lora_k.values()):
                m.enabled = False

            scored = {}
            for mode in ("frozen", "g2b_qk_lora", "g2b_qonly_branch"):
                s = score_arm_multi(meta, p1_all, picks_by_mode[mode], [mode] * n, or_d["mention_in_p1"])
                qa_prompts = [build_qa_prompt("D2b", str(meta[i]["question"]), [bp[j] for j in (p1_all[i] + picks_by_mode[mode][i])]) for i in range(n)]
                preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=24, max_new_tokens=20)
                em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
                scored[mode] = {
                    "chain_full_pct": s["chain_full_pct"],
                    "e2e_em_pct": round(100.0 * float(np.mean(em_h)), 2),
                    "chain_hits": s["chain_hits"],
                    "em_hits": em_h,
                }

            tango = {
                "qk_vs_frozen_chain": paired_binary_noninferiority(scored["frozen"]["chain_hits"], scored["g2b_qk_lora"]["chain_hits"], margin_pp=0.0),
                "qk_vs_frozen_em": paired_binary_noninferiority(scored["frozen"]["em_hits"], scored["g2b_qk_lora"]["em_hits"], margin_pp=0.0),
                "qonly_vs_frozen_chain": paired_binary_noninferiority(scored["frozen"]["chain_hits"], scored["g2b_qonly_branch"]["chain_hits"], margin_pp=0.0),
                "qonly_vs_frozen_em": paired_binary_noninferiority(scored["frozen"]["em_hits"], scored["g2b_qonly_branch"]["em_hits"], margin_pp=0.0),
            }
            c_eval[f"depth_{dep}"] = {
                "ceiling_pct": round(100.0 * float(np.mean(d10_h if dep == 10 else d20_h)), 2),
                "arms": {k: {"chain_full_pct": v["chain_full_pct"], "e2e_em_pct": v["e2e_em_pct"]} for k, v in scored.items()},
                "tango": tango,
            }
            print(
                f"[G2b EVAL {cname:8s} d={dep}] frozen={scored['frozen']['chain_full_pct']:.1f}%/{scored['frozen']['e2e_em_pct']:.1f}EM | "
                f"qk_lora={scored['g2b_qk_lora']['chain_full_pct']:.1f}%/{scored['g2b_qk_lora']['e2e_em_pct']:.1f}EM "
                f"(ch={tango['qk_vs_frozen_chain']['diff_pp']:+.2f} {tango['qk_vs_frozen_chain']['tango_95_ci_pp']}, em={tango['qk_vs_frozen_em']['diff_pp']:+.2f}) | "
                f"qonly={scored['g2b_qonly_branch']['chain_full_pct']:.1f}%/{scored['g2b_qonly_branch']['e2e_em_pct']:.1f}EM "
                f"(ch={tango['qonly_vs_frozen_chain']['diff_pp']:+.2f}, em={tango['qonly_vs_frozen_em']['diff_pp']:+.2f})",
                flush=True,
            )
        eval_out[cname] = c_eval

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "experiment": "P3_G2b_SecondRead_BranchOnly_LoRA_4B",
        "n_train": len(train_pool),
        "n_val": len(val_pool),
        "val_history": val_history,
        "checkpoint": str(ckpt_p),
        "eval": eval_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    (RESULTS_P3 / "exp_p3_b2_g2b_lora.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["controls_4b", "depth20_4b", "small_gdn_b2", "g2b_lora"],
        choices=["controls_4b", "depth20_4b", "small_gdn_b2", "g2b_lora"],
    )
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    ensure_dirs()
    RESULTS_P3.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    for t in args.tasks:
        print(f"\n{'='*72}\nSTARTING {t}\n{'='*72}", flush=True)
        if t == "controls_4b":
            run_controls_4b(device)
        elif t == "depth20_4b":
            run_depth20_4b(device)
        elif t == "small_gdn_b2":
            run_small_gdn_b2(device)
        elif t == "g2b_lora":
            run_g2b_second_read_lora(device)


if __name__ == "__main__":
    main()
