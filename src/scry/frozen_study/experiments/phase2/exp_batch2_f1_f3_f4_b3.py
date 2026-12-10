from __future__ import annotations

import argparse
import gc
import json
import re
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    apply_rotary_pos_emb,
    repeat_kv,
)

from scry.frozen_study.retrieval.prompts import FEWSHOT_D2B, build_qa_prompt, compute_em_and_f1
from scry.frozen_study.retrieval.bm25 import bm25_tokenize as _bm25_tok
from scry.frozen_study.prefill.cache import restore_hybrid_cache, snapshot_hybrid_cache
from scry.frozen_study.prefill.cache import greedy_decode_bs1_cached as _greedy_decode_bare_lm
from scry.frozen_study.prefill.probes import apply_head_logistic_np
from scry.frozen_study.retrieval.adasparse import extract_adasparse_kept as _extract_adasparse_kept
from scry.frozen_study.retrieval.bm25 import STOPWORDS, bm25_word_idf
from scry.frozen_study.retrieval.bm25 import FastSparseBM25
from scry.frozen_study.retrieval.prompts import extract_oracle_additions_multi, score_arm_multi
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts, get_stop_ids as _get_stop_ids
from scry.frozen_study.experiments.common import (
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    batched_greedy_decode_with_margin,
    ensure_dirs,
    extract_gdn_qkvgb_from_module,
    get_qwen35_layers,
    load_dataset_cell,
    load_qwen35_model,
)
from scry.frozen_study.experiments.phase2.exp_batch1_a4_b0_b1_f2_b2 import _apply_rope_delta_on_keys
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority


def _split_sentences(txt: str) -> List[Tuple[str, int, int]]:
    out = []
    for m in re.finditer(r"[^.!?\n]+[.!?\n]*", txt):
        s = m.group(0).strip()
        if s:
            out.append((s, m.start(), m.end()))
    return out or [(txt, 0, len(txt))]


@torch.inference_mode()
def run_f1_thinking_in_branch(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    meta, bp, bm25 = cell["meta"][:500], cell["bp"], cell["bm25"]
    n = len(meta)
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    hm_frozen = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
    stop_ids = _get_stop_ids(tok)

    ctx4_texts: List[List[str]] = []
    for i in range(n):
        g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
        d2 = bm25.search_text_topk(meta[i]["question"], k=2, exclude=[g1, g2])
        ctx4_texts.append([bp[g1], bp[d2[0]], bp[g2], bp[d2[1]]])

    p_direct = [build_qa_prompt("D2b", meta[i]["question"], ctx4_texts[i]) for i in range(n)]
    preds_dir, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, p_direct, model_id, device, batch_size=24, max_new_tokens=20)
    em_dir = [int(compute_em_and_f1(preds_dir[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]

    torch.manual_seed(42)
    old_pad = tok.padding_side
    tok.padding_side = "left"
    thoughts: List[str] = []
    thought_tok_lens: List[int] = []
    th_prompts = [
        f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n" + "\n".join(f"[{k+1}] {t}" for k, t in enumerate(ctx4_texts[i])) +
        f"\n\nQuestion: {meta[i]['question']}\nThink briefly step by step (max 3 short sentences):{asst_hdr}"
        for i in range(n)
    ]
    for s in range(0, n, 24):
        enc = tok(th_prompts[s : s + 24], return_tensors="pt", padding=True, add_special_tokens=False)
        inp, am = enc["input_ids"].to(device), enc["attention_mask"].to(device)
        gen = model.generate(
            input_ids=inp, attention_mask=am, max_new_tokens=64, do_sample=True,
            temperature=0.6, top_p=0.95, pad_token_id=tok.pad_token_id,
        )
        new_g = gen[:, inp.shape[1]:]
        for bi in range(new_g.shape[0]):
            tids = []
            for x in new_g[bi].tolist():
                if x in (tok.eos_token_id, tok.pad_token_id):
                    break
                tids.append(int(x))
            thought_tok_lens.append(len(tids))
            thoughts.append(tok.decode(tids, skip_special_tokens=True).strip())
    tok.padding_side = old_pad

    last_sents: List[str] = []
    last_sent_toks: List[int] = []
    words8_list: List[str] = []
    words8_toks: List[int] = []
    th_cue_str = f"\nThink briefly step by step (max 3 short sentences):{asst_hdr}"

    for i in range(n):
        sents = _split_sentences(thoughts[i])
        ls = sents[-1][0] if sents else thoughts[i]
        last_sents.append(ls)
        last_sent_toks.append(len(tok.encode(ls, add_special_tokens=False)))

        pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:"
        full_s = pre
        p_ranges = []
        for idx_p, pt in enumerate(ctx4_texts[i], start=1):
            hdr = f"\n[{idx_p}] "
            st = len(full_s) + len(hdr)
            full_s += hdr + pt
            p_ranges.append((st, len(full_s)))
        q_part = f"\n\nQuestion: {meta[i]['question']}{th_cue_str}"
        th_cs = len(full_s) + len(q_part)
        full_s += q_part + thoughts[i]
        enc = tok(full_s, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        p_tidx_per = [[] for _ in range(4)]
        p_csl_per = [[] for _ in range(4)]
        th_tidx = []
        for ti, (cs, ce) in enumerate(offs):
            if ce <= cs:
                continue
            if ce > th_cs:
                th_tidx.append(ti)
            else:
                for pi_k, (pst, pen) in enumerate(p_ranges):
                    if ce > pst and cs < pen:
                        p_tidx_per[pi_k].append(ti)
                        p_csl_per[pi_k].append((max(0, cs - pst), min(pen - pst, ce - pst)))
                        break
        if not th_tidx:
            th_tidx = [len(ids) - 1]
        rs, re_ = th_tidx[0], th_tidx[-1] + 1
        flat_p = [t for sub in p_tidx_per for t in sub]
        p_idx_t = torch.tensor(flat_p, dtype=torch.long, device=device)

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
        a_flat = apply_head_logistic_np(r128, hm_frozen)
        a_per, pos = [], 0
        for sub in p_tidx_per:
            a_per.append(a_flat[pos : pos + len(sub)])
            pos += len(sub)
        kept, _, _ = _extract_adasparse_kept(meta[i]["question"], ctx4_texts[i], p_csl_per, a_per, bm25, k_max=8)
        w8_str = ", ".join([w for w, _ in kept])
        words8_list.append(w8_str)
        words8_toks.append(len(tok.encode(w8_str, add_special_tokens=False)))

    def _score_turn1(carry_list: List[str], label: str) -> Tuple[List[int], List[str]]:
        prompts = [
            f"{FEWSHOT_D2B}Reference passages:\n" + "\n".join(f"[{k+1}] {t}" for k, t in enumerate(ctx4_texts[i])) +
            f"\n\nQuestion: {meta[i]['question']}\n{label}{carry_list[i]}\nAnswer:"
            for i in range(n)
        ]
        preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, prompts, model_id, device, batch_size=24, max_new_tokens=20)
        em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
        return em_h, preds

    em_instream, pr_in = _score_turn1(thoughts, "Reasoning: ")
    em_lastsent, pr_ls = _score_turn1(last_sents, "Note: ")
    em_words8, pr_w8 = _score_turn1(words8_list, "Key terms: ")

    t2_em: Dict[str, List[int]] = {}
    for arm_k, carry_l, ans_l in [
        ("direct", [""] * n, preds_dir),
        ("instream_64tok", thoughts, pr_in),
        ("branch_last_sent", last_sents, pr_ls),
        ("branch_8words", words8_list, pr_w8),
    ]:
        t2_prompts = [
            f"{FEWSHOT_D2B}Reference passages:\n" + "\n".join(f"[{k+1}] {t}" for k, t in enumerate(ctx4_texts[i])) +
            f"\n\nPrevious turn:\nQ: {meta[(i + 1) % n]['question']}\n{carry_l[(i + 1) % n]}\nA: {ans_l[(i + 1) % n]}" +
            f"\n\nQuestion: {meta[i]['question']}\nAnswer:"
            for i in range(n)
        ]
        p2, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, t2_prompts, model_id, device, batch_size=24, max_new_tokens=20)
        t2_em[arm_k] = [int(compute_em_and_f1(p2[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "experiment": "F1_Thinking_in_a_Branch_4B_2Wiki500",
        "n": n,
        "arms": {
            "direct": {"turn1_em_pct": round(100 * float(np.mean(em_dir)), 2), "turn2_em_pct": round(100 * float(np.mean(t2_em["direct"])), 2), "retained_thought_toks": 0.0, "turn1_hits": em_dir},
            "instream_64tok": {"turn1_em_pct": round(100 * float(np.mean(em_instream)), 2), "turn2_em_pct": round(100 * float(np.mean(t2_em["instream_64tok"])), 2), "retained_thought_toks": round(float(np.mean(thought_tok_lens)), 1), "turn1_hits": em_instream},
            "branch_last_sent": {"turn1_em_pct": round(100 * float(np.mean(em_lastsent)), 2), "turn2_em_pct": round(100 * float(np.mean(t2_em["branch_last_sent"])), 2), "retained_thought_toks": round(float(np.mean(last_sent_toks)), 1), "turn1_hits": em_lastsent},
            "branch_8words": {"turn1_em_pct": round(100 * float(np.mean(em_words8)), 2), "turn2_em_pct": round(100 * float(np.mean(t2_em["branch_8words"])), 2), "retained_thought_toks": round(float(np.mean(words8_toks)), 1), "turn1_hits": em_words8},
        },
        "tango_vs_direct": {
            "instream_vs_direct": paired_binary_noninferiority(em_dir, em_instream, margin_pp=0.0),
            "lastsent_vs_direct": paired_binary_noninferiority(em_dir, em_lastsent, margin_pp=0.0),
            "words8_vs_direct": paired_binary_noninferiority(em_dir, em_words8, margin_pp=0.0),
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[F1 DONE] {json.dumps({k: {sk: sv for sk, sv in v.items() if sk != 'turn1_hits'} for k, v in res['arms'].items()})}", flush=True)
    (RESULTS_P2 / "exp_f1_thinking_in_branch.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


@torch.inference_mode()
def _compute_passage_gdn_operator(
    q_s: torch.Tensor, k_s: torch.Tensor, v_s: torch.Tensor, g_s: torch.Tensor, b_s: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    L, H_k, d_k = k_s.shape
    H_v, d_v = v_s.shape[1], v_s.shape[2]
    rep = H_v // H_k
    k_f = k_s.float()
    k_f = k_f * torch.rsqrt((k_f * k_f).sum(dim=-1, keepdim=True) + 1e-6)
    if rep > 1:
        k_f = k_f.repeat_interleave(rep, dim=1)
    v_f = v_s.float()
    alpha = g_s.float().exp()
    beta = b_s.float()

    phi_p = torch.eye(d_k, dtype=torch.float32, device=k_f.device).unsqueeze(0).expand(H_v, -1, -1).clone()
    delta_p = torch.zeros((H_v, d_k, d_v), dtype=torch.float32, device=k_f.device)
    for t in range(L):
        kt = k_f[t]
        vt = v_f[t]
        bt = beta[t][:, None]
        at = alpha[t][:, None, None]
        k_phi = torch.einsum("hd,hde->he", kt, phi_p)
        phi_p = at * (phi_p - (bt * kt).unsqueeze(-1) * k_phi.unsqueeze(1))
        delta_p = at * delta_p
        kv_mem = torch.einsum("hdv,hd->hv", delta_p, kt)
        delta_p = delta_p + kt.unsqueeze(-1) * ((vt - kv_mem) * bt).unsqueeze(-2)

    scalar_gamma = alpha.prod(dim=0)
    return phi_p, delta_p, scalar_gamma


def _low_rank_svd_state(mat_h_dk_dv: torch.Tensor, rank: int) -> torch.Tensor:
    m = torch.nan_to_num(mat_h_dk_dv.float(), nan=0.0, posinf=0.0, neginf=0.0)
    try:
        U, S, Vh = torch.linalg.svd(m, full_matrices=False, driver="gesvd")
    except RuntimeError:
        U, S, Vh = torch.linalg.svd(m.cpu(), full_matrices=False)
        U, S, Vh = U.to(m.device), S.to(m.device), Vh.to(m.device)
    return torch.einsum("hkr,hr,hrv->hkv", U[:, :, :rank], S[:, :rank], Vh[:, :rank, :])


@torch.inference_mode()
def run_f3_state_composition(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    n = 200
    meta, bp = cell["meta"][:n], cell["bp"]
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    full_layers, gdn_layers = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    gdn_indices = [i for i, _ in gdn_layers]
    user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
    stop_ids = _get_stop_ids(tok)

    pre_str = f"{user_hdr}{FEWSHOT_D2B}Reference passages:"
    ids_pre = tok.encode(pre_str, add_special_tokens=False)
    pre_len = len(ids_pre)

    out_s0 = model.model(input_ids=torch.tensor([ids_pre], dtype=torch.long, device=device), use_cache=True, return_dict=True)
    cache_s0 = getattr(out_s0, "cache", None) or out_s0.past_key_values
    snap_s0 = snapshot_hybrid_cache(cache_s0)

    arm_names = [
        "seq_ceiling",
        "one_passage_only",
        "no_passage_floor",
        "naive_delta_add_contrast",
        "arm1_hypic_exact_dense",
        "arm2_scalar_op_full_delta",
        "arm2_scalar_op_rank64",
        "arm2_scalar_op_rank16",
        "arm2_scalar_op_rank4",
    ]
    hits: Dict[str, List[int]] = {a: [] for a in arm_names}

    def _answer_from_cache(cache_obj: Any, pos_len: int, q_str: str, aliases: List[str]) -> int:
        cont_ids = tok.encode(f"\n\nQuestion: {q_str}\nAnswer:{asst_hdr}", add_special_tokens=False)
        out_c = model(
            input_ids=torch.tensor([cont_ids], dtype=torch.long, device=device),
            cache=cache_obj,
            cache_position=torch.arange(pos_len, pos_len + len(cont_ids), device=device),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        pred, _ = _greedy_decode_bare_lm(model, tok, out_c.logits[0, -1], cache_obj, pos_len + len(cont_ids), stop_ids, device, max_new=20)
        return int(compute_em_and_f1(pred, aliases)[0])

    print(f"[F3 4B] Running State Composition (HYPIC exact + rank 4/16/64 vs seq/naive/1p/0p) on N={n}...", flush=True)
    for i in range(n):
        q = str(meta[i]["question"])
        aliases = meta[i].get("aliases") or [meta[i]["answer"]]
        g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
        seg_a_str = f"\n[1] {bp[g1]}"
        seg_b_str = f"\n[2] {bp[g2]}"
        ids_a = tok.encode(seg_a_str, add_special_tokens=False)
        ids_b = tok.encode(seg_b_str, add_special_tokens=False)
        la, lb = len(ids_a), len(ids_b)

        restore_hybrid_cache(cache_s0, snap_s0)
        hits["no_passage_floor"].append(_answer_from_cache(cache_s0, pre_len, q, aliases))

        restore_hybrid_cache(cache_s0, snap_s0)
        ids_ab = ids_a + ids_b
        _ = model.model(
            input_ids=torch.tensor([ids_ab], dtype=torch.long, device=device),
            cache=cache_s0,
            cache_position=torch.arange(pre_len, pre_len + la + lb, device=device),
            use_cache=True,
            return_dict=True,
        )
        hits["seq_ceiling"].append(_answer_from_cache(cache_s0, pre_len + la + lb, q, aliases))

        restore_hybrid_cache(cache_s0, snap_s0)
        cap_a: Dict[int, torch.Tensor] = {}
        orig_gdn = {}

        def _mk_cap(store: Dict[int, torch.Tensor]):
            def _factory(l_idx: int, orig_fn: Any):
                def _w(self_mod, hidden_states, *args, **kwargs):
                    store[l_idx] = hidden_states.detach()
                    return orig_fn(hidden_states, *args, **kwargs)
                return _w
            return _factory

        for l_idx, mod in gdn_layers:
            orig_gdn[l_idx] = mod.forward
            mod.forward = types.MethodType(_mk_cap(cap_a)(l_idx, orig_gdn[l_idx]), mod)
        _ = model.model(
            input_ids=torch.tensor([ids_a], dtype=torch.long, device=device),
            cache=cache_s0,
            cache_position=torch.arange(pre_len, pre_len + la, device=device),
            use_cache=True,
            return_dict=True,
        )
        for l_idx, mod in gdn_layers:
            mod.forward = orig_gdn[l_idx]
        snap_a = snapshot_hybrid_cache(cache_s0)
        hits["one_passage_only"].append(_answer_from_cache(cache_s0, pre_len + la, q, aliases))

        restore_hybrid_cache(cache_s0, snap_s0)
        cap_b: Dict[int, torch.Tensor] = {}
        for l_idx, mod in gdn_layers:
            mod.forward = types.MethodType(_mk_cap(cap_b)(l_idx, orig_gdn[l_idx]), mod)
        _ = model.model(
            input_ids=torch.tensor([ids_b], dtype=torch.long, device=device),
            cache=cache_s0,
            cache_position=torch.arange(pre_len, pre_len + lb, device=device),
            use_cache=True,
            return_dict=True,
        )
        for l_idx, mod in gdn_layers:
            mod.forward = orig_gdn[l_idx]
        snap_b = snapshot_hybrid_cache(cache_s0)

        ops_a, ops_b_indep, ops_b_hypic = {}, {}, {}
        for l_idx, mod in gdn_layers:
            cs0 = snap_s0[l_idx]["conv_states"][0]
            csa = snap_a[l_idx]["conv_states"][0]
            qa, ka, va, ga, ba = extract_gdn_qkvgb_from_module(mod, cap_a[l_idx], conv_state_in=cs0)
            ops_a[l_idx] = _compute_passage_gdn_operator(qa, ka, va, ga, ba)
            qb, kb, vb, gb, bb = extract_gdn_qkvgb_from_module(mod, cap_b[l_idx], conv_state_in=cs0)
            ops_b_indep[l_idx] = _compute_passage_gdn_operator(qb, kb, vb, gb, bb)
            qbh, kbh, vbh, gbh, bbh = extract_gdn_qkvgb_from_module(mod, cap_b[l_idx], conv_state_in=csa)
            ops_b_hypic[l_idx] = _compute_passage_gdn_operator(qbh, kbh, vbh, gbh, bbh)

        w_seam = min(8, lb)
        restore_hybrid_cache(cache_s0, snap_a)
        _ = model.model(
            input_ids=torch.tensor([ids_b[:w_seam]], dtype=torch.long, device=device),
            cache=cache_s0,
            cache_position=torch.arange(pre_len + la, pre_len + la + w_seam, device=device),
            use_cache=True,
            return_dict=True,
        )
        snap_a_seam = snapshot_hybrid_cache(cache_s0)

        rotary_emb = model.model.rotary_emb
        delta_b = torch.full((lb,), la, dtype=torch.long, device=device)
        target_kv_len = pre_len + la + lb

        def _splice_fullattn_kv(target_cache: Any, use_seam: bool = False) -> None:
            for l_idx in full_indices:
                if use_seam and w_seam < lb:
                    k_head = snap_a_seam[l_idx]["keys"]
                    v_head = snap_a_seam[l_idx]["values"]
                    k_b_tail = snap_b[l_idx]["keys"][:, :, pre_len + w_seam : pre_len + lb, :]
                    v_b_tail = snap_b[l_idx]["values"][:, :, pre_len + w_seam : pre_len + lb, :]
                    k_b_rot = _apply_rope_delta_on_keys(k_b_tail, delta_b[w_seam:], rotary_emb)
                    target_cache.layers[l_idx].keys = torch.cat([k_head, k_b_rot], dim=2)
                    target_cache.layers[l_idx].values = torch.cat([v_head, v_b_tail], dim=2)
                elif use_seam:
                    target_cache.layers[l_idx].keys = snap_a_seam[l_idx]["keys"].clone()
                    target_cache.layers[l_idx].values = snap_a_seam[l_idx]["values"].clone()
                else:
                    k_a = snap_a[l_idx]["keys"]
                    v_a = snap_a[l_idx]["values"]
                    k_b_only = snap_b[l_idx]["keys"][:, :, pre_len : pre_len + lb, :]
                    v_b_only = snap_b[l_idx]["values"][:, :, pre_len : pre_len + lb, :]
                    k_b_rot = _apply_rope_delta_on_keys(k_b_only, delta_b, rotary_emb)
                    target_cache.layers[l_idx].keys = torch.cat([k_a, k_b_rot], dim=2)
                    target_cache.layers[l_idx].values = torch.cat([v_a, v_b_only], dim=2)

        def _eval_composed(gdn_mode: str, rank: int = 0) -> int:
            restore_hybrid_cache(cache_s0, snap_b)
            _splice_fullattn_kv(cache_s0, use_seam=(gdn_mode == "hypic_exact"))
            for l_idx in gdn_indices:
                s0_t = snap_s0[l_idx]["recurrent_states"][0]
                s0_l = s0_t.float()
                sa_l = snap_a[l_idx]["recurrent_states"][0].float()
                sb_l = snap_b[l_idx]["recurrent_states"][0].float()
                phi_a, del_a, gam_a = ops_a[l_idx]
                phi_b, del_b, gam_b = ops_b_hypic[l_idx] if gdn_mode == "hypic_exact" else ops_b_indep[l_idx]
                if gdn_mode == "naive":
                    s_new = s0_l + (sa_l - s0_l) + (sb_l - s0_l)
                elif gdn_mode == "hypic_exact":
                    s_after_a = torch.einsum("hde,hef->hdf", phi_a, s0_l[0]) + del_a
                    s_new = (torch.einsum("hde,hef->hdf", phi_b, s_after_a) + del_b).unsqueeze(0)
                elif gdn_mode == "scalar_op":
                    da = _low_rank_svd_state(del_a, rank) if rank > 0 else del_a
                    db = _low_rank_svd_state(del_b, rank) if rank > 0 else del_b
                    s_after_a = gam_a[:, None, None] * s0_l[0] + da
                    s_new = (gam_b[:, None, None] * s_after_a + db).unsqueeze(0)
                else:
                    raise ValueError(gdn_mode)
                cache_s0.layers[l_idx].recurrent_states[0] = s_new.to(s0_t.dtype)
                lay_g = cache_s0.layers[l_idx]
                if hasattr(lay_g, "cumulative_length_linear"):
                    lay_g.cumulative_length_linear = torch.tensor(target_kv_len, dtype=torch.long, device=lay_g.cumulative_length_linear.device)
            return _answer_from_cache(cache_s0, target_kv_len, q, aliases)

        hits["naive_delta_add_contrast"].append(_eval_composed("naive"))
        hits["arm1_hypic_exact_dense"].append(_eval_composed("hypic_exact"))
        hits["arm2_scalar_op_full_delta"].append(_eval_composed("scalar_op", rank=0))
        hits["arm2_scalar_op_rank64"].append(_eval_composed("scalar_op", rank=64))
        hits["arm2_scalar_op_rank16"].append(_eval_composed("scalar_op", rank=16))
        hits["arm2_scalar_op_rank4"].append(_eval_composed("scalar_op", rank=4))

        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(
                f"  [F3 {i+1}/{n}] seq={100*np.mean(hits['seq_ceiling']):.1f}% | 0p={100*np.mean(hits['no_passage_floor']):.1f}% | "
                f"naive={100*np.mean(hits['naive_delta_add_contrast']):.1f}% | hypic={100*np.mean(hits['arm1_hypic_exact_dense']):.1f}% | "
                f"sc_full={100*np.mean(hits['arm2_scalar_op_full_delta']):.1f}% | r16={100*np.mean(hits['arm2_scalar_op_rank16']):.1f}% | r4={100*np.mean(hits['arm2_scalar_op_rank4']):.1f}%",
                flush=True,
            )

    del model
    gc.collect()
    torch.cuda.empty_cache()

    seq_em = round(100.0 * float(np.mean(hits["seq_ceiling"])), 2)
    flr_em = round(100.0 * float(np.mean(hits["no_passage_floor"])), 2)
    summary = {
        a: {
            "em_pct": round(100.0 * float(np.mean(hits[a])), 2),
            "pct_of_seq_gain": round(100.0 * (100.0 * float(np.mean(hits[a])) - flr_em) / max(0.01, seq_em - flr_em), 1),
            "em_hits": hits[a],
        }
        for a in arm_names
    }
    res = {"experiment": "F3_State_Composition_HYPIC_and_LowRank_4B", "n": n, "arms": summary, "elapsed_s": round(time.time() - t0, 1)}
    (RESULTS_P2 / "exp_f3_state_composition.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


@torch.inference_mode()
def run_f4_attention_notes(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    n = 300
    meta, bp, bm25 = cell["meta"][:n], cell["bp"], cell["bm25"]
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    hm_frozen = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, _, _ = _get_chat_parts(tok, model_id)

    unique_pids = sorted({int(meta[i]["gold_bank_pair"][0]) for i in range(n)} | {int(meta[i]["gold_bank_pair"][1]) for i in range(n)})
    print(f"[F4 4B] Compressing {len(unique_pids)} unique gold passages to ~25% tokens (attn-notes, lead, tfidf, gen-30tok)...", flush=True)

    notes_attn: Dict[int, str] = {}
    notes_lead: Dict[int, str] = {}
    notes_tfidf: Dict[int, str] = {}
    tok_counts: Dict[str, List[int]] = {k: [] for k in ("full", "attn_25", "lead_25", "tfidf_25", "gen_30tok")}

    for pid in unique_pids:
        txt = bp[pid]
        sents = _split_sentences(txt)
        full_toks = len(tok.encode(txt, add_special_tokens=False))
        tok_counts["full"].append(full_toks)
        budget = max(16, int(round(0.25 * full_toks)))

        lead_s, cur_t = [], 0
        for s, _, _ in sents:
            st = len(tok.encode(s, add_special_tokens=False))
            if not lead_s or cur_t + st <= budget:
                lead_s.append(s); cur_t += st
            else:
                break
        notes_lead[pid] = " ".join(lead_s)
        tok_counts["lead_25"].append(len(tok.encode(notes_lead[pid], add_special_tokens=False)))

        tf_scores = []
        for s, _, _ in sents:
            ws = [w for w in _bm25_tok(s) if w not in STOPWORDS]
            tf_scores.append(float(np.mean([bm25_word_idf(bm25, w) for w in ws])) if ws else 0.0)
        sel_idx = []
        cur_t = 0
        for si in np.argsort(tf_scores)[::-1]:
            st = len(tok.encode(sents[int(si)][0], add_special_tokens=False))
            if not sel_idx or cur_t + st <= budget:
                sel_idx.append(int(si)); cur_t += st
        sel_idx.sort()
        notes_tfidf[pid] = " ".join(sents[j][0] for j in sel_idx)
        tok_counts["tfidf_25"].append(len(tok.encode(notes_tfidf[pid], add_special_tokens=False)))

        pre = f"{user_hdr}Passage:\n"
        full_s = pre + txt + "\n\nKey facts:"
        p_cs, p_ce = len(pre), len(pre) + len(txt)
        q_cs = p_ce + len("\n\n")
        enc = tok(full_s, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        p_tidx, p_csl, q_tidx = [], [], []
        for ti, (cs, ce) in enumerate(offs):
            if ce <= cs:
                continue
            if ce > p_cs and cs < p_ce:
                p_tidx.append(ti); p_csl.append((max(0, cs - p_cs), min(len(txt), ce - p_cs)))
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
        a1d = apply_head_logistic_np(r128, hm_frozen)

        sent_sc = []
        for _, sst, sen in sents:
            vals = [float(a1d[ti]) for ti, (cs, ce) in enumerate(p_csl) if ce > sst and cs < sen]
            sent_sc.append(float(np.mean(vals)) if vals else 0.0)
        sel_a, cur_t = [], 0
        for si in np.argsort(sent_sc)[::-1]:
            st = len(tok.encode(sents[int(si)][0], add_special_tokens=False))
            if cur_t + st <= budget:
                sel_a.append(int(si)); cur_t += st
        if not sel_a:
            best_s = sents[int(np.argmax(sent_sc))][0]
            notes_attn[pid] = tok.decode(tok.encode(best_s, add_special_tokens=False)[:budget], skip_special_tokens=True)
        else:
            sel_a.sort()
            notes_attn[pid] = " ".join(sents[j][0] for j in sel_a)
        tok_counts["attn_25"].append(len(tok.encode(notes_attn[pid], add_special_tokens=False)))

    sum_prompts = [f"Summarize the key named facts in this passage in at most 25 words:\n{bp[pid]}\nSummary:" for pid in unique_pids]
    sum_texts, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, sum_prompts, model_id, device, batch_size=24, max_new_tokens=30)
    notes_gen = {pid: sum_texts[k] for k, pid in enumerate(unique_pids)}
    for pid in unique_pids:
        tok_counts["gen_30tok"].append(len(tok.encode(notes_gen[pid], add_special_tokens=False)))

    em_res: Dict[str, Any] = {}
    ret_res: Dict[str, Any] = {}
    pid_to_local = {pid: idx for idx, pid in enumerate(unique_pids)}

    for name, nmap in [
        ("full_passage", {pid: bp[pid] for pid in unique_pids}),
        ("attn_notes_25", notes_attn),
        ("lead_25", notes_lead),
        ("tfidf_25", notes_tfidf),
        ("gen_summary_30tok", notes_gen),
    ]:
        qa_p = [build_qa_prompt("D2b", meta[i]["question"], [nmap[int(meta[i]["gold_bank_pair"][0])], nmap[int(meta[i]["gold_bank_pair"][1])]]) for i in range(n)]
        preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_p, model_id, device, batch_size=24, max_new_tokens=20)
        em_h = [int(compute_em_and_f1(preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
        em_res[name] = {"em_pct": round(100.0 * float(np.mean(em_h)), 2), "em_hits": em_h}

        note_bank = [nmap[pid] for pid in unique_pids]
        nb_bm = FastSparseBM25(note_bank)
        ch_hits = []
        for i in range(n):
            g1, g2 = pid_to_local[int(meta[i]["gold_bank_pair"][0])], pid_to_local[int(meta[i]["gold_bank_pair"][1])]
            h1 = nb_bm.search_text_topk(meta[i]["question"], k=2)
            h2 = nb_bm.search_text_topk(f"{meta[i]['question']} {note_bank[h1[0]]}", k=2, exclude=h1)
            u = set(h1) | set(h2)
            ch_hits.append(int((g1 in u) and (g2 in u)))
        ret_res[name] = {"note_bank_chain_pct": round(100.0 * float(np.mean(ch_hits)), 2), "chain_hits": ch_hits}

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "experiment": "F4_Attention_Selected_Notes_4B",
        "n_questions": n,
        "n_unique_passages": len(unique_pids),
        "mean_tokens_stored": {k: round(float(np.mean(v)), 1) for k, v in tok_counts.items()},
        "qa_em": em_res,
        "note_bank_retrieval": ret_res,
        "tango_attn_vs_lead_em": paired_binary_noninferiority(em_res["lead_25"]["em_hits"], em_res["attn_notes_25"]["em_hits"], margin_pp=0.0),
        "tango_attn_vs_tfidf_em": paired_binary_noninferiority(em_res["tfidf_25"]["em_hits"], em_res["attn_notes_25"]["em_hits"], margin_pp=0.0),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"[F4 DONE] EM={ {k: v['em_pct'] for k, v in em_res.items()} } | Ret={ {k: v['note_bank_chain_pct'] for k, v in ret_res.items()} }", flush=True)
    (RESULTS_P2 / "exp_f4_attention_notes.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


@torch.inference_mode()
def run_b3_evidence_bias(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    cell = load_dataset_cell("2wiki")
    n = 250
    meta, bp, bm25 = cell["meta"][:n], cell["bp"], cell["bm25"]
    model, tok, model_id = load_qwen35_model("qwen35_4b", device)
    hm_frozen = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    w_head = hm_frozen["w"].numpy().reshape(8, 16)
    full_layers, _ = get_qwen35_layers(model)
    full_indices = [i for i, _ in full_layers]
    user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
    stop_ids = _get_stop_ids(tok)
    rng = np.random.default_rng(77)

    out_np: Dict[str, Any] = {}
    for npass in (4, 20):
        arms_em: Dict[str, List[int]] = {
            "bias_0.0": [],
            "read_allheads_0.5": [],
            "read_allheads_1.0": [],
            "read_allheads_2.0": [],
            "read_posheads_1.0": [],
            "read_posheads_2.0": [],
            "random_allheads_1.0": [],
            "gold_passages_ceiling_1.0": [],
            "gold_passages_ceiling_2.0": [],
        }
        for i in range(n):
            q = str(meta[i]["question"])
            aliases = meta[i].get("aliases") or [meta[i]["answer"]]
            g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
            dists = bm25.search_text_topk(q, k=npass - 2, exclude=[g1, g2])
            chosen = dists[: (npass - 2) // 2] + [g1, g2] + dists[(npass - 2) // 2 : npass - 2]
            gold_set_pos = {(npass - 2) // 2, (npass - 2) // 2 + 1}

            pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:"
            prefix_str = pre
            p_ranges, gold_ranges = [], []
            for idx_p, pid in enumerate(chosen):
                hdr = f"\n[{idx_p + 1}] "
                st = len(prefix_str) + len(hdr)
                prefix_str += hdr + bp[pid]
                en = len(prefix_str)
                p_ranges.append((st, en))
                if idx_p in gold_set_pos:
                    gold_ranges.append((st, en))

            enc_pre = tok(prefix_str, add_special_tokens=False, return_offsets_mapping=True)
            ids_pre, offs_pre = enc_pre["input_ids"], enc_pre["offset_mapping"]
            p_tidx, gold_tidx = [], []
            for ti, (cs, ce) in enumerate(offs_pre):
                if ce <= cs:
                    continue
                if any(ce > ps and cs < pe for ps, pe in p_ranges):
                    p_tidx.append(ti)
                    if any(ce > gs and cs < ge for gs, ge in gold_ranges):
                        gold_tidx.append(ti)
            snap_len = len(ids_pre)

            out_pre = model.model(input_ids=torch.tensor([ids_pre], dtype=torch.long, device=device), use_cache=True, return_dict=True)
            cache = getattr(out_pre, "cache", None) or out_pre.past_key_values
            snap = snapshot_hybrid_cache(cache)

            ids_br = tok.encode(f"\n\nQuestion: {q}", add_special_tokens=False)
            q_start_rel = len(tok.encode("\n\nQuestion:", add_special_tokens=False))
            qs_r, qe_r = min(q_start_rel, len(ids_br) - 1), len(ids_br)
            p_idx_t = torch.tensor(p_tidx, dtype=torch.long, device=device)
            cap: Dict[int, torch.Tensor] = {}
            orig_f = {}

            def _mw_r(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*hidden_states.shape[:-1], -1, hd * 2), 2, dim=-1)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, _ = apply_rotary_pos_emb(q_s, q_s, cos, sin)
                    k_full = cache.layers[l_idx].keys
                    k_rep = repeat_kv(k_full, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0, :, qs_r:qe_r, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(snap_len + qs_r, snap_len + qe_r, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(k_full.shape[2], device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                    return out_f
                return _w

            for l_idx, mod in full_layers:
                orig_f[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw_r(l_idx, orig_f[l_idx]), mod)
            _ = model.model(input_ids=torch.tensor([ids_br], dtype=torch.long, device=device), cache=cache, cache_position=torch.arange(snap_len, snap_len + len(ids_br), device=device), use_cache=True, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_f[l_idx]

            r128 = torch.cat([cap[l] for l in full_indices], dim=0)
            r128 = r128 / r128.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            a1d = apply_head_logistic_np(r128, hm_frozen)
            k_hi = min(len(p_tidx), max(8, int(round(0.15 * len(p_tidx)))))
            read_hi = [p_tidx[int(k)] for k in np.argsort(a1d)[::-1][:k_hi]]
            rand_hi = [p_tidx[int(k)] for k in rng.choice(len(p_tidx), size=k_hi, replace=False)]

            def _eval_bias(target_tidx: List[int], bias_val: float, pos_heads_only: bool) -> int:
                restore_hybrid_cache(cache, snap)
                t_tensor = torch.tensor(target_tidx, dtype=torch.long, device=device) if (target_tidx and bias_val != 0.0) else None
                orig_b = {}
                if t_tensor is not None:
                    def _mk_b(li_pos: int, orig_fn: Any):
                        pos_h_mask = torch.tensor((w_head[li_pos] > 0.0), dtype=torch.bool, device=device)
                        def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                            ql = hidden_states.shape[1]
                            if attention_mask is None:
                                klen = (cache.layers[self_attn.layer_idx].get_seq_length() + ql) if cache is not None else snap_len + ql
                                am = torch.zeros((1, 16 if pos_heads_only else 1, ql, klen), dtype=hidden_states.dtype, device=hidden_states.device)
                                if ql > 1:
                                    q_abs = torch.arange(klen - ql, klen, device=hidden_states.device).unsqueeze(1)
                                    k_abs = torch.arange(klen, device=hidden_states.device).unsqueeze(0)
                                    am = am.masked_fill(k_abs > q_abs, torch.finfo(hidden_states.dtype).min)
                            else:
                                klen = attention_mask.shape[-1]
                                if attention_mask.dtype == torch.bool:
                                    am = torch.zeros_like(attention_mask, dtype=hidden_states.dtype).masked_fill(
                                        ~attention_mask, torch.finfo(hidden_states.dtype).min
                                    )
                                else:
                                    am = attention_mask.to(hidden_states.dtype)
                                am = am.expand(1, 16, ql, klen).clone() if pos_heads_only else am.clone()
                            if pos_heads_only:
                                tok_b = torch.zeros(am.shape[-1], dtype=am.dtype, device=am.device)
                                tok_b[t_tensor] = bias_val
                                am = am + pos_h_mask.to(am.dtype).view(1, -1, 1, 1) * tok_b.view(1, 1, 1, -1)
                            else:
                                am[:, :, :, t_tensor] = am[:, :, :, t_tensor] + bias_val
                            return orig_fn(hidden_states, position_embeddings, attention_mask=am, cache=cache, **kwargs)
                        return _w
                    for li_pos, (l_idx, mod) in enumerate(full_layers):
                        orig_b[l_idx] = mod.forward
                        mod.forward = types.MethodType(_mk_b(li_pos, orig_b[l_idx]), mod)

                cont_ids = tok.encode(f"\n\nQuestion: {q}\nAnswer:{asst_hdr}", add_special_tokens=False)
                out_c = model(input_ids=torch.tensor([cont_ids], dtype=torch.long, device=device), cache=cache, cache_position=torch.arange(snap_len, snap_len + len(cont_ids), device=device), use_cache=True, logits_to_keep=1, return_dict=True)
                pred, _ = _greedy_decode_bare_lm(model, tok, out_c.logits[0, -1], cache, snap_len + len(cont_ids), stop_ids, device, max_new=20)
                for l_idx, mod in full_layers:
                    if l_idx in orig_b:
                        mod.forward = orig_b[l_idx]
                return int(compute_em_and_f1(pred, aliases)[0])

            arms_em["bias_0.0"].append(_eval_bias([], 0.0, False))
            arms_em["read_allheads_0.5"].append(_eval_bias(read_hi, 0.5, False))
            arms_em["read_allheads_1.0"].append(_eval_bias(read_hi, 1.0, False))
            arms_em["read_allheads_2.0"].append(_eval_bias(read_hi, 2.0, False))
            arms_em["read_posheads_1.0"].append(_eval_bias(read_hi, 1.0, True))
            arms_em["read_posheads_2.0"].append(_eval_bias(read_hi, 2.0, True))
            arms_em["random_allheads_1.0"].append(_eval_bias(rand_hi, 1.0, False))
            arms_em["gold_passages_ceiling_1.0"].append(_eval_bias(gold_tidx, 1.0, False))
            arms_em["gold_passages_ceiling_2.0"].append(_eval_bias(gold_tidx, 2.0, False))

        out_np[f"npass_{npass}"] = {
            "arms": {k: {"em_pct": round(100.0 * float(np.mean(v)), 2), "em_hits": v} for k, v in arms_em.items()},
            "tango_vs_bias0": {k: paired_binary_noninferiority(arms_em["bias_0.0"], v, margin_pp=0.0) for k, v in arms_em.items() if k != "bias_0.0"},
        }
        print(f"[B3 npass={npass:2d}] { {k: round(100*float(np.mean(v)), 2) for k, v in arms_em.items()} }", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    res = {"experiment": "B3_Evidence_Bias_At_Answer_Time_4B", "n": n, "by_context_len": out_np, "elapsed_s": round(time.time() - t0, 1)}
    (RESULTS_P2 / "exp_b3_evidence_bias.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["f1", "f3", "f4", "b3"], choices=["f1", "f3", "f4", "b3"])
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()
    ensure_dirs()
    device = torch.device(args.device)
    if "f1" in args.tasks:
        run_f1_thinking_in_branch(device)
    if "f3" in args.tasks:
        run_f3_state_composition(device)
    if "f4" in args.tasks:
        run_f4_attention_notes(device)
    if "b3" in args.tasks:
        run_b3_evidence_bias(device)


if __name__ == "__main__":
    main()
