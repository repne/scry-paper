#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parents[2] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch

from scry.frozen_study.config import (
    WAVE3_MODEL_TAGS,
    get_repo_root,
    get_results_dir,
    resolve_model_id,
    resolve_weight_path,
)
from scry.frozen_study.prefill.cache import (
    batched_greedy_decode_generic,
    get_chat_parts,
    get_stop_ids,
    greedy_decode_bs1_cached,
    restore_hybrid_cache,
    snapshot_hybrid_cache,
)
from scry.frozen_study.prefill.datasets import build_or_load_wave3_confirm_bank
from scry.frozen_study.prefill.hooks import (
    capture_c_qmax_branch,
    get_attention_layers,
    load_model_and_tokenizer,
)
from scry.frozen_study.prefill.probes import (
    apply_head_logistic_np,
    load_verified_head_weights,
)
from scry.frozen_study.retrieval.adasparse import (
    ADA_CFG,
    build_classic_tfidf_prf_terms,
    extract_adasparse_kept,
    shuffle_attn_list,
    terms_from_kept,
)
from scry.frozen_study.retrieval.bm25 import (
    FastSparseBM25,
    bm25_tokenize,
    build_weighted_added_bm25_terms,
    search_bm25_topL_scores,
)
from scry.frozen_study.retrieval.fusion import fuse_shafer76_ds_with_rel
from scry.frozen_study.retrieval.glr import GLR_BM25, decode_glr_text_span_multi
from scry.frozen_study.retrieval.prompts import (
    FEWSHOT_D2B,
    build_bridge_prompt,
    build_qa_prompt,
    build_search_query_prompt,
    compute_em_and_f1,
    extract_oracle_additions_multi,
    score_arm_multi,
    score_title_chain_hits,
)
from scry.frozen_study.stats.noninferiority import paired_binary_noninferiority


def log_wave3_start(tag: str, results_dir: Path) -> str:
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(get_repo_root()), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        sha = "unknown"
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    log_p = results_dir / "wave3_run_log.txt"
    log_p.parent.mkdir(parents=True, exist_ok=True)
    with open(log_p, "a", encoding="utf-8") as f:
        f.write(f"{ts} | sha={sha} | {tag}\n")
    return sha


@torch.inference_mode()
def run_live_1stream_one_question(
    i: int,
    model_tag: str,
    model: Any,
    tok: Any,
    hm_frozen: Dict[str, Any],
    meta: Sequence[Dict[str, Any]],
    bp: Sequence[str],
    p1_bm: Sequence[Sequence[int]],
    bm25: FastSparseBM25,
    attn_layers: Sequence[Tuple[int, Any]],
    user_hdr: str,
    asst_hdr: str,
    stop_ids: set[int],
    device: torch.device,
    record_details: bool = True,
) -> Dict[str, Any]:
    is_qwen = model_tag.startswith("qwen35")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    q = str(meta[i]["question"])
    j0, j1 = int(p1_bm[i][0]), int(p1_bm[i][1])
    p1_txt, p2_txt = bp[j0], bp[j1]
    pre = f"{user_hdr}{FEWSHOT_D2B}Reference passages:\n[1] "
    mid = "\n[2] "
    prefix_str = pre + p1_txt + mid + p2_txt
    p1_cs, p1_ce = len(pre), len(pre) + len(p1_txt)
    p2_cs, p2_ce = p1_ce + len(mid), p1_ce + len(mid) + len(p2_txt)
    enc_pre = tok(prefix_str, add_special_tokens=False, return_offsets_mapping=True)
    ids_pre, offs_pre = enc_pre["input_ids"], enc_pre["offset_mapping"]
    p1_tidx, p1_csl, p2_tidx, p2_csl = [], [], [], []
    for ti, (cs, ce) in enumerate(offs_pre):
        if ce <= cs:
            continue
        if ce > p1_cs and cs < p1_ce:
            p1_tidx.append(ti)
            p1_csl.append((max(0, cs - p1_cs), min(len(p1_txt), ce - p1_cs)))
        elif ce > p2_cs and cs < p2_ce:
            p2_tidx.append(ti)
            p2_csl.append((max(0, cs - p2_cs), min(len(p2_txt), ce - p2_cs)))
    snap_len = len(ids_pre)

    out_pre = model.model(
        input_ids=torch.tensor([ids_pre], dtype=torch.long, device=device),
        use_cache=True,
        return_dict=True,
    )
    cache = getattr(out_pre, "cache", None) or out_pre.past_key_values
    snap = snapshot_hybrid_cache(cache) if is_qwen else None

    ids_br = tok.encode(f"\n\nQuestion: {q}", add_special_tokens=False)
    q_start_rel = len(tok.encode("\n\nQuestion:", add_special_tokens=False))
    qs_r, qe_r = min(q_start_rel, len(ids_br) - 1), len(ids_br)
    p_idx_t = torch.tensor(p1_tidx + p2_tidx, dtype=torch.long, device=device)

    r_qm, _ = capture_c_qmax_branch(
        model=model,
        cache=cache,
        ids_br=ids_br,
        snap_len=snap_len,
        qs_r=qs_r,
        qe_r=qe_r,
        p_idx_t=p_idx_t,
        attn_layers=attn_layers,
        device=device,
        is_qwen35=is_qwen,
        return_raw_mass=False,
    )

    l1 = len(p1_tidx)
    a_1d = apply_head_logistic_np(r_qm, hm_frozen)
    a_pair = [a_1d[:l1].astype(np.float32), a_1d[l1:].astype(np.float32)]
    cs_pair = [p1_csl, p2_csl]

    kept, _, _ = extract_adasparse_kept(
        q,
        [p1_txt, p2_txt],
        cs_pair,
        a_pair,
        bm25,
        k_max=int(ADA_CFG["k_max"]),
        alpha_mass=float(ADA_CFG["alpha_mass"]),
        tau_rel=float(ADA_CFG["tau_rel"]),
    )
    tw_ada8 = terms_from_kept(q, kept, beta=float(ADA_CFG["beta_sparse"]))
    if record_details:
        res_ada50 = search_bm25_topL_scores(bm25, tw_ada8, L=50, exclude=[j0, j1])
        p2_ids = [d for d, _ in res_ada50[:2]]
        if len(p2_ids) < 2:
            p2_ids = bm25.search_text_topk(q, k=2, exclude=[j0, j1])
    else:
        p2_ids = bm25.search_weighted_topk(tw_ada8, k=2, exclude=[j0, j1])
        res_ada50 = []

    if is_qwen:
        restore_hybrid_cache(cache, snap)
    else:
        cache.crop(-len(ids_br))

    cont_str = f"\n[3] {bp[p2_ids[0]]}\n[4] {bp[p2_ids[1]]}\n\nQuestion: {q}\nAnswer:{asst_hdr}"
    ids_cont = tok.encode(cont_str, add_special_tokens=False)
    out_c = model(
        input_ids=torch.tensor([ids_cont], dtype=torch.long, device=device),
        cache=cache,
        cache_position=torch.arange(snap_len, snap_len + len(ids_cont), device=device),
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    pred_ans, dec_toks = greedy_decode_bs1_cached(
        model, tok, out_c.logits[0, -1], cache, snap_len + len(ids_cont), stop_ids, device, max_new=20
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = 1000.0 * (time.perf_counter() - t0)
    em_hit = int(compute_em_and_f1(pred_ans, meta[i].get("aliases") or [meta[i]["answer"]])[0])
    g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
    u4 = {j0, j1, p2_ids[0], p2_ids[1]}

    res: Dict[str, Any] = {
        "p2": p2_ids,
        "pred_ans": pred_ans,
        "chain_hit": int((g1 in u4) and (g2 in u4)),
        "em_hit": em_hit,
        "ms": ms,
        "prefill_toks": snap_len + len(ids_br) + len(ids_cont),
        "branch_toks": len(ids_br),
        "decode_toks": dec_toks,
    }
    if record_details:
        res["res_ada50"] = res_ada50
        res["ada8_words_weights"] = [(w, round(float(ADA_CFG["beta_sparse"]) * float(p), 4)) for w, p in kept]
        res["a_pair"] = a_pair
        res["cs_pair"] = cs_pair
    return res


@torch.inference_mode()
def run_2pass_one_question_timing(
    i: int,
    kind: str,
    model: Any,
    tok: Any,
    meta: Sequence[Dict[str, Any]],
    bp: Sequence[str],
    p1_bm: Sequence[Sequence[int]],
    bm25: FastSparseBM25,
    user_hdr: str,
    asst_hdr: str,
    stop_ids: set[int],
    device: torch.device,
) -> Dict[str, Any]:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()

    q = str(meta[i]["question"])
    j0, j1 = int(p1_bm[i][0]), int(p1_bm[i][1])
    p1_prefill, p1_dec = 0, 0
    if kind == "whole_top1":
        p2_ids = bm25.search_text_topk(f"{q} {bp[j0]}", k=2, exclude=[j0, j1])
    elif kind in ("gen_bridge_3shot", "gen_bridge_3shot_w4"):
        bp_str = f"{user_hdr}{build_bridge_prompt(q, [bp[j0], bp[j1]], few_shot=True)}{asst_hdr}"
        ids_b = tok.encode(bp_str, add_special_tokens=False)
        p1_prefill = len(ids_b)
        out_b = model(input_ids=torch.tensor([ids_b], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1, return_dict=True)
        c_b = getattr(out_b, "cache", None) or out_b.past_key_values
        br_txt, p1_dec = greedy_decode_bs1_cached(model, tok, out_b.logits[0, -1], c_b, len(ids_b), stop_ids, device, max_new=20)
        br_c = br_txt.strip().split("\n")[0].strip(" .,:;\"'") if br_txt.strip() else ""
        if kind == "gen_bridge_3shot":
            p2_ids = bm25.search_text_topk(f"{q} {br_c}", k=2, exclude=[j0, j1])
        else:
            p2_ids = bm25.search_weighted_topk(
                build_weighted_added_bm25_terms(q, br_c, mode="per_term", weight_val=4.0), k=2, exclude=[j0, j1]
            )
    elif kind == "gen_query_w4":
        qp_str = f"{user_hdr}{build_search_query_prompt(q, [bp[j0], bp[j1]])}{asst_hdr}"
        ids_b = tok.encode(qp_str, add_special_tokens=False)
        p1_prefill = len(ids_b)
        out_b = model(input_ids=torch.tensor([ids_b], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1, return_dict=True)
        c_b = getattr(out_b, "cache", None) or out_b.past_key_values
        qr_txt, p1_dec = greedy_decode_bs1_cached(model, tok, out_b.logits[0, -1], c_b, len(ids_b), stop_ids, device, max_new=32)
        qr_c = re.sub(r"^(search\s*query|query)\s*:\s*", "", qr_txt.strip().split("\n")[0] if qr_txt.strip() else "", flags=re.IGNORECASE).strip(" .,:;\"'")
        p2_ids = bm25.search_weighted_topk(
            build_weighted_added_bm25_terms(q, qr_c, mode="per_term", weight_val=4.0), k=2, exclude=[j0, j1]
        )
    else:
        raise ValueError(kind)

    qa_str = f"{user_hdr}{build_qa_prompt('D2b', q, [bp[j0], bp[j1], bp[p2_ids[0]], bp[p2_ids[1]]])}{asst_hdr}"
    ids_qa = tok.encode(qa_str, add_special_tokens=False)
    out_qa = model(input_ids=torch.tensor([ids_qa], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1, return_dict=True)
    c_qa = getattr(out_qa, "cache", None) or out_qa.past_key_values
    pred_ans, qa_dec = greedy_decode_bs1_cached(model, tok, out_qa.logits[0, -1], c_qa, len(ids_qa), stop_ids, device, max_new=20)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ms = 1000.0 * (time.perf_counter() - t0)
    em_hit = int(compute_em_and_f1(pred_ans, meta[i].get("aliases") or [meta[i]["answer"]])[0])
    g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
    u4 = {j0, j1, p2_ids[0], p2_ids[1]}
    return {
        "p2": p2_ids,
        "chain_hit": int((g1 in u4) and (g2 in u4)),
        "em_hit": em_hit,
        "ms": ms,
        "prefill_toks": p1_prefill + len(ids_qa),
        "decode_toks": p1_dec + qa_dec,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 3 Sealed 2WikiMultihopQA Confirmation Runner")
    ap.add_argument("--build_bank_only", action="store_true")
    ap.add_argument("--model_tag", type=str, choices=list(WAVE3_MODEL_TAGS), default="qwen35_4b")
    ap.add_argument("--n_timing", type=int, default=500)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out_dir", type=Path, default=None, help="Output directory (default: artifacts/results/wave3)")
    args = ap.parse_args()

    out_dir = args.out_dir or get_results_dir("wave3")
    out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    git_sha = log_wave3_start(f"wave3_confirm_{'bank_only' if args.build_bank_only else args.model_tag}", out_dir)

    pkg = build_or_load_wave3_confirm_bank()
    if args.build_bank_only:
        return

    meta = pkg["meta"]
    bp = pkg["bank_passages"]
    p_norm_titles = pkg["passage_norm_titles"]
    n = len(meta)
    device = torch.device(args.device)
    model_id = resolve_model_id(args.model_tag)

    hm_frozen, weight_sha = load_verified_head_weights(args.model_tag, verify_sha256=True)
    print(f"[WAVE 3 WEIGHTS VERIFIED] {args.model_tag} sha256={weight_sha[:16]}...", flush=True)

    bm25 = FastSparseBM25(bp)
    p4_bm = [bm25.search_text_topk(m["question"], k=4) for m in meta]
    p1_bm = [row[:2] for row in p4_bm]
    or_d = extract_oracle_additions_multi(meta, bp, p1_bm)

    model, tok, _ = load_model_and_tokenizer(args.model_tag, device=device)
    user_hdr, asst_hdr, _ = get_chat_parts(tok, model_id)
    stop_ids = get_stop_ids(tok)
    attn_layers = get_attention_layers(model, is_qwen35=args.model_tag.startswith("qwen35"))

    t_live_all = time.time()
    p2_live_ada: List[List[int]] = []
    live_em_hits: List[int] = []
    live_prefill_toks: List[int] = []
    live_branch_toks: List[int] = []
    live_decode_toks: List[int] = []
    res_ada50_all: List[List[Tuple[int, float]]] = []
    ada8_words_weights: List[List[Tuple[str, float]]] = []
    live_attn_all: List[List[np.ndarray]] = []
    live_cs_all: List[List[List[Tuple[int, int]]]] = []

    for i in range(n):
        r = run_live_1stream_one_question(
            i, args.model_tag, model, tok, hm_frozen,
            meta, bp, p1_bm, bm25, attn_layers,
            user_hdr, asst_hdr, stop_ids, device, record_details=True,
        )
        p2_live_ada.append(r["p2"])
        live_em_hits.append(r["em_hit"])
        live_prefill_toks.append(r["prefill_toks"])
        live_branch_toks.append(r["branch_toks"])
        live_decode_toks.append(r["decode_toks"])
        res_ada50_all.append(r["res_ada50"])
        ada8_words_weights.append(r["ada8_words_weights"])
        live_attn_all.append(r["a_pair"])
        live_cs_all.append(r["cs_pair"])
        if (i + 1) % 250 == 0 or (i + 1) == n:
            dt = time.time() - t_live_all
            print(
                f"  [LIVE 1-STREAM {args.model_tag}] {i + 1}/{n} ({dt:.1f}s | {1000.0 * dt / (i + 1):.1f} ms/q) "
                f"em={100.0 * np.mean(live_em_hits):.2f}%",
                flush=True,
            )

    p2_live_glr, glr_adds, p2_ds_span_ada8, ds_rel_glr, ds_rel_ada, p2_shuf = [], [], [], [], [], []
    for i in range(n):
        q = str(meta[i]["question"])
        pids = p1_bm[i]
        p_texts = [bp[pids[0]], bp[pids[1]]]
        sp = decode_glr_text_span_multi(p_texts, live_cs_all[i], live_attn_all[i], **GLR_BM25)
        glr_adds.append(sp)
        res_glr50 = search_bm25_topL_scores(
            bm25, [(t, float(c)) for t, c in Counter(bm25_tokenize(f"{q} {sp}")).items()], L=50, exclude=pids
        )
        p2_g = [d for d, _ in res_glr50[:2]] or bm25.search_text_topk(q, k=2, exclude=pids)
        p2_live_glr.append(p2_g)
        ds_sc, r1, r2 = fuse_shafer76_ds_with_rel(res_glr50, res_ada50_all[i], tau=2.0)
        ds_rel_glr.append(round(r1, 5))
        ds_rel_ada.append(round(r2, 5))
        p2_ds_span_ada8.append([d for d, _ in ds_sc[:2]] or p2_live_ada[i])

        s_l = shuffle_attn_list(live_attn_all, i)
        kept_s, _, _ = extract_adasparse_kept(
            q, p_texts, live_cs_all[i], s_l, bm25,
            k_max=int(ADA_CFG["k_max"]), alpha_mass=float(ADA_CFG["alpha_mass"]), tau_rel=float(ADA_CFG["tau_rel"]),
        )
        p2_shuf.append(bm25.search_weighted_topk(terms_from_kept(q, kept_s, beta=float(ADA_CFG["beta_sparse"])), k=2, exclude=pids))

    gb_prompts = [build_bridge_prompt(meta[i]["question"], [bp[p1_bm[i][0]], bp[p1_bm[i][1]]], few_shot=True) for i in range(n)]
    gb, gbp, gbg = batched_greedy_decode_generic(model, tok, gb_prompts, model_id, device, batch_size=24, max_new_tokens=20)
    gb = [x.strip(" .,:;\"'") for x in gb]

    gq_prompts = [build_search_query_prompt(meta[i]["question"], [bp[p1_bm[i][0]], bp[p1_bm[i][1]]]) for i in range(n)]
    gq, gqp, gqg = batched_greedy_decode_generic(model, tok, gq_prompts, model_id, device, batch_size=24, max_new_tokens=32)
    gq = [re.sub(r"^(search\s*query|query)\s*:\s*", "", x, flags=re.IGNORECASE).strip(" .,:;\"'") for x in gq]

    p2_w1 = [bm25.search_text_topk(f"{meta[i]['question']} {bp[p1_bm[i][0]]}", k=2, exclude=p1_bm[i]) for i in range(n)]
    p2_tfidf = [
        bm25.search_weighted_topk(
            build_classic_tfidf_prf_terms(meta[i]["question"], [bp[p1_bm[i][0]], bp[p1_bm[i][1]]], bm25, beta_sparse=6.0, k_max=8),
            k=2, exclude=p1_bm[i],
        )
        for i in range(n)
    ]
    p2_gb = [bm25.search_text_topk(f"{meta[i]['question']} {gb[i]}", k=2, exclude=p1_bm[i]) for i in range(n)]
    p2_gb_w4 = [
        bm25.search_weighted_topk(build_weighted_added_bm25_terms(meta[i]["question"], gb[i], mode="per_term", weight_val=4.0), k=2, exclude=p1_bm[i])
        for i in range(n)
    ]
    p2_gq_w4, p2_ds_ada8_gq4, ds_rel_gq4 = [], [], []
    for i in range(n):
        res_gq50 = search_bm25_topL_scores(
            bm25, build_weighted_added_bm25_terms(meta[i]["question"], gq[i], mode="per_term", weight_val=4.0), L=50, exclude=p1_bm[i]
        )
        p2_gq_w4.append([d for d, _ in res_gq50[:2]] or bm25.search_text_topk(meta[i]["question"], k=2, exclude=p1_bm[i]))
        ds_2p, _, r_gq = fuse_shafer76_ds_with_rel(res_ada50_all[i], res_gq50, tau=2.0)
        ds_rel_gq4.append(round(r_gq, 5))
        p2_ds_ada8_gq4.append([d for d, _ in ds_2p[:2]] or p2_live_ada[i])
    p2_or = [bm25.search_text_topk(f"{meta[i]['question']} {or_d['span_added'][i]}", k=2, exclude=p1_bm[i]) for i in range(n)]

    p2_lookup = {
        "1step_k4": [row[2:4] for row in p4_bm],
        "whole_top1": p2_w1,
        "ctrl_tfidf_prf_k8": p2_tfidf,
        "gen_bridge_3shot": p2_gb,
        "gen_bridge_3shot_w4": p2_gb_w4,
        "gen_query_w4": p2_gq_w4,
        "oracle_span": p2_or,
        "live_glr_span": p2_live_glr,
        "live_1stream_adasparse_k8": p2_live_ada,
        "control_shuffled_ada8": p2_shuf,
        "sec_shafer76_ds_span_ada8": p2_ds_span_ada8,
        "sec_shafer76_ds_ada8_gq4": p2_ds_ada8_gq4,
    }
    added_lookup = {
        "1step_k4": ([""] * n, False),
        "whole_top1": (["whole1"] * n, False),
        "ctrl_tfidf_prf_k8": (["tfidf8"] * n, False),
        "gen_bridge_3shot": (gb, True),
        "gen_bridge_3shot_w4": (gb, False),
        "gen_query_w4": (gq, True),
        "oracle_span": (or_d["span_added"], False),
        "live_glr_span": (glr_adds, True),
        "live_1stream_adasparse_k8": (["live_ada8"] * n, False),
        "control_shuffled_ada8": (["shuf"] * n, False),
        "sec_shafer76_ds_span_ada8": (["ds_span_ada8"] * n, False),
        "sec_shafer76_ds_ada8_gq4": (["ds_ada8_gq4"] * n, False),
    }

    arms: Dict[str, Any] = {}
    for aname, p2l in p2_lookup.items():
        atxt, save_flag = added_lookup[aname]
        arms[aname] = score_arm_multi(meta, p1_bm, p2l, atxt, or_d["mention_in_p1"], save_added_texts=save_flag)
        t_pct, t_hits = score_title_chain_hits(meta, p_norm_titles, p1_bm, p2l)
        arms[aname]["title_chain_pct"] = t_pct
        arms[aname]["title_chain_hits"] = t_hits
        arms[aname]["p2_picks"] = p2l

    arms["live_1stream_adasparse_k8"]["e2e_em_pct"] = round(100.0 * float(np.mean(live_em_hits)), 3)
    arms["live_1stream_adasparse_k8"]["em_hits"] = live_em_hits
    arms["live_1stream_adasparse_k8"]["mean_prefill_toks"] = round(float(np.mean(live_prefill_toks)), 1)
    arms["live_1stream_adasparse_k8"]["mean_branch_toks"] = round(float(np.mean(live_branch_toks)), 1)
    arms["live_1stream_adasparse_k8"]["mean_decode_toks"] = round(float(np.mean(live_decode_toks)), 2)

    em_arms = [
        "whole_top1", "ctrl_tfidf_prf_k8", "gen_bridge_3shot", "gen_bridge_3shot_w4",
        "gen_query_w4", "live_glr_span", "sec_shafer76_ds_span_ada8", "sec_shafer76_ds_ada8_gq4",
    ]
    for aname in em_arms:
        qa_prompts = [build_qa_prompt("D2b", meta[i]["question"], [bp[j] for j in (p1_bm[i] + p2_lookup[aname][i])]) for i in range(n)]
        qa_preds, qa_pt, _ = batched_greedy_decode_generic(model, tok, qa_prompts, model_id, device, batch_size=24, max_new_tokens=20)
        em_h = [int(compute_em_and_f1(qa_preds[i], meta[i].get("aliases") or [meta[i]["answer"]])[0]) for i in range(n)]
        arms[aname]["e2e_em_pct"] = round(100.0 * float(np.mean(em_h)), 3)
        arms[aname]["em_hits"] = em_h
        arms[aname]["qa_prompt_toks"] = round(float(np.mean(qa_pt)), 1)

    w1_ch = arms["whole_top1"]["chain_hits"]
    t_sz = n // 3
    thirds = [
        round(100.0 * float(np.mean(w1_ch[:t_sz])), 2),
        round(100.0 * float(np.mean(w1_ch[t_sz : 2 * t_sz])), 2),
        round(100.0 * float(np.mean(w1_ch[2 * t_sz :])), 2),
    ]

    prim = arms["live_1stream_adasparse_k8"]
    primary_5_baselines = ["whole_top1", "ctrl_tfidf_prf_k8", "gen_bridge_3shot", "gen_bridge_3shot_w4", "gen_query_w4"]
    tango_chain_vs_prim = {b: paired_binary_noninferiority(arms[b]["chain_hits"], prim["chain_hits"], margin_pp=0.0) for b in primary_5_baselines + ["live_glr_span"]}
    tango_em_vs_prim = {b: paired_binary_noninferiority(arms[b]["em_hits"], prim["em_hits"], margin_pp=2.0) for b in primary_5_baselines + ["live_glr_span"]}
    tango_secondary = {
        "ds_span_ada8_vs_ada8_chain": paired_binary_noninferiority(prim["chain_hits"], arms["sec_shafer76_ds_span_ada8"]["chain_hits"], margin_pp=0.0),
        "ds_span_ada8_vs_ada8_em": paired_binary_noninferiority(prim["em_hits"], arms["sec_shafer76_ds_span_ada8"]["em_hits"], margin_pp=2.0),
        "ds_span_ada8_vs_gq4_chain": paired_binary_noninferiority(arms["gen_query_w4"]["chain_hits"], arms["sec_shafer76_ds_span_ada8"]["chain_hits"], margin_pp=3.5),
        "ds_span_ada8_vs_gq4_em": paired_binary_noninferiority(arms["gen_query_w4"]["em_hits"], arms["sec_shafer76_ds_span_ada8"]["em_hits"], margin_pp=2.0),
        "ds_ada8_gq4_vs_gq4_chain": paired_binary_noninferiority(arms["gen_query_w4"]["chain_hits"], arms["sec_shafer76_ds_ada8_gq4"]["chain_hits"], margin_pp=0.0),
        "ds_ada8_gq4_vs_gq4_em": paired_binary_noninferiority(arms["gen_query_w4"]["em_hits"], arms["sec_shafer76_ds_ada8_gq4"]["em_hits"], margin_pp=0.0),
    }

    primary_5_checks = {b: bool(tango_chain_vs_prim[b]["tango_95_ci_pp"][0] > 0.0) for b in primary_5_baselines}
    secondary_checks: Dict[str, Any] = {
        "em_sup_vs_whole_top1": bool(tango_em_vs_prim["whole_top1"]["tango_95_ci_pp"][0] > 0.0),
        "em_sup_vs_tfidf8": bool(tango_em_vs_prim["ctrl_tfidf_prf_k8"]["tango_95_ci_pp"][0] > 0.0),
        "em_ni2_vs_gen3_1sided95": bool(tango_em_vs_prim["gen_bridge_3shot"]["tango_1sided_95_lower_pp"] > -2.0),
        "em_ni2_vs_gb_w4_1sided95": bool(tango_em_vs_prim["gen_bridge_3shot_w4"]["tango_1sided_95_lower_pp"] > -2.0),
        "em_sup_vs_gq4": bool(tango_em_vs_prim["gen_query_w4"]["tango_95_ci_pp"][0] > 0.0),
        "chain_sup_vs_gen3": bool(tango_chain_vs_prim["gen_bridge_3shot"]["tango_95_ci_pp"][0] > 0.0),
        "chain_sup_vs_gb_w4": bool(tango_chain_vs_prim["gen_bridge_3shot_w4"]["tango_95_ci_pp"][0] > 0.0),
        "ds_span_ada8_within_3.5_of_gq4_point": bool(tango_secondary["ds_span_ada8_vs_gq4_chain"]["diff_pp"] >= -3.5),
        "ds_ada8_gq4_beats_gq4_chain": bool(tango_secondary["ds_ada8_gq4_vs_gq4_chain"]["tango_95_ci_pp"][0] > 0.0),
    }

    by_type: Dict[str, Any] = {}
    for qtype in sorted(set(m["question_type"] for m in meta)):
        t_idx = [i for i, m in enumerate(meta) if m["question_type"] == qtype]
        by_type[qtype] = {
            "n": len(t_idx),
            "arms": {
                a: {
                    "chain_pct": round(100.0 * float(np.mean([arms[a]["chain_hits"][i] for i in t_idx])), 2),
                    "em_pct": round(100.0 * float(np.mean([arms[a]["em_hits"][i] for i in t_idx])), 2) if "em_hits" in arms[a] else None,
                }
                for a in [
                    "whole_top1",
                    "ctrl_tfidf_prf_k8",
                    "gen_bridge_3shot",
                    "gen_bridge_3shot_w4",
                    "gen_query_w4",
                    "live_1stream_adasparse_k8",
                    "sec_shafer76_ds_span_ada8",
                    "sec_shafer76_ds_ada8_gq4",
                ]
            },
        }

    token_summary = {
        "live_1stream_ada8_prefill_toks": arms["live_1stream_adasparse_k8"]["mean_prefill_toks"],
        "live_1stream_ada8_branch_toks": arms["live_1stream_adasparse_k8"]["mean_branch_toks"],
        "live_1stream_ada8_decode_toks": arms["live_1stream_adasparse_k8"]["mean_decode_toks"],
        "two_pass_gen3_prefill_toks": round(float(np.mean(gbp) + arms["gen_bridge_3shot"]["qa_prompt_toks"]), 1),
        "two_pass_gb_w4_prefill_toks": round(float(np.mean(gbp) + arms["gen_bridge_3shot_w4"]["qa_prompt_toks"]), 1),
        "two_pass_gq4_prefill_toks": round(float(np.mean(gqp) + arms["gen_query_w4"]["qa_prompt_toks"]), 1),
        "gen3_bridge_decode_toks": round(float(np.mean(gbg)), 2),
        "gq4_query_decode_toks": round(float(np.mean(gqg)), 2),
    }

    record_p = out_dir / f"wave3_2wiki_sealed_{args.model_tag}.json"
    record = {
        "experiment": "Wave3_Sealed_2Wiki_Confirmation_Half1",
        "git_sha": git_sha,
        "model_tag": args.model_tag,
        "model_id": model_id,
        "frozen_weight_file": resolve_weight_path(args.model_tag).name,
        "frozen_weight_sha256": weight_sha,
        "n_confirm_half1": n,
        "confirm_type_counts": pkg["confirm_type_counts"],
        "reserve_half2_count": pkg["reserve_half2_count"],
        "reserve_half2_touched": False,
        "bank_checks": {
            "total_bank_passages": len(bp),
            "confirm_context_len": pkg["confirm_context_len"],
            "train_added_passages": pkg["train_added_passages"],
            "train_passages_sharing_confirm_gold_norm_title": pkg["train_passages_sharing_confirm_gold_norm_title"],
            "whole_top1_chain_by_thirds_pct": thirds,
        },
        "primary_endpoint_applies_to_this_model": args.model_tag == "qwen35_4b",
        "primary_endpoint_5_checks": primary_5_checks,
        "primary_endpoint_pass": bool(all(primary_5_checks.values())),
        "secondary_checks": secondary_checks,
        "arms": arms,
        "tango_chain_vs_prim": tango_chain_vs_prim,
        "tango_em_vs_prim": tango_em_vs_prim,
        "tango_secondary": tango_secondary,
        "by_question_type": by_type,
        "token_summary": token_summary,
        "ada8_words_weights_per_q": ada8_words_weights,
        "ds_reliabilities_per_q": {"r_glr": ds_rel_glr, "r_ada8": ds_rel_ada, "r_gq4": ds_rel_gq4},
        "full_record_saved_before_timing_s": round(time.time() - t_all, 1),
    }
    record_p.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"[WAVE 3 SAVED] {record_p} | PRIMARY_5_PASS={record['primary_endpoint_pass']}", flush=True)

    del live_attn_all, live_cs_all, res_ada50_all
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n_t = min(args.n_timing, n)
    for wi in range(n_t, min(n, n_t + 5)):
        run_live_1stream_one_question(
            wi, args.model_tag, model, tok, hm_frozen, meta, bp, p1_bm, bm25, attn_layers,
            user_hdr, asst_hdr, stop_ids, device, record_details=False,
        )
        run_2pass_one_question_timing(wi, "gen_bridge_3shot", model, tok, meta, bp, p1_bm, bm25, user_hdr, asst_hdr, stop_ids, device)

    t_rows: Dict[str, List[Dict[str, Any]]] = {
        "live_1stream_adasparse_k8": [],
        "two_pass_whole_top1": [],
        "two_pass_gen_bridge_3shot": [],
        "two_pass_gen_bridge_3shot_w4": [],
        "two_pass_gen_query_w4": [],
    }
    for i in range(n_t):
        t_rows["live_1stream_adasparse_k8"].append(
            run_live_1stream_one_question(
                i, args.model_tag, model, tok, hm_frozen, meta, bp, p1_bm, bm25, attn_layers,
                user_hdr, asst_hdr, stop_ids, device, record_details=False,
            )
        )
        for kind, key in [
            ("whole_top1", "two_pass_whole_top1"),
            ("gen_bridge_3shot", "two_pass_gen_bridge_3shot"),
            ("gen_bridge_3shot_w4", "two_pass_gen_bridge_3shot_w4"),
            ("gen_query_w4", "two_pass_gen_query_w4"),
        ]:
            t_rows[key].append(
                run_2pass_one_question_timing(i, kind, model, tok, meta, bp, p1_bm, bm25, user_hdr, asst_hdr, stop_ids, device)
            )

    t_summary: Dict[str, Any] = {}
    for k, rows in t_rows.items():
        ms_arr = [r["ms"] for r in rows]
        t_summary[k] = {
            "n": len(rows),
            "chain_pct": round(100.0 * float(np.mean([r["chain_hit"] for r in rows])), 2),
            "e2e_em_pct": round(100.0 * float(np.mean([r["em_hit"] for r in rows])), 2),
            "mean_ms": round(float(np.mean(ms_arr)), 1),
            "median_ms": round(float(np.median(ms_arr)), 1),
            "p95_ms": round(float(np.percentile(ms_arr, 95)), 1),
            "mean_prefill_toks": round(float(np.mean([r["prefill_toks"] for r in rows])), 1),
            "mean_decode_toks": round(float(np.mean([r["decode_toks"] for r in rows])), 2),
        }
    l_ms = t_summary["live_1stream_adasparse_k8"]["mean_ms"]
    l_med = t_summary["live_1stream_adasparse_k8"]["median_ms"]
    t_summary["derived"] = {
        "read_plus_snap_overhead_ms": round(l_ms - t_summary["two_pass_whole_top1"]["mean_ms"], 1),
        "speedup_vs_gen3_mean": round(t_summary["two_pass_gen_bridge_3shot"]["mean_ms"] / l_ms, 2),
        "speedup_vs_gb_w4_mean": round(t_summary["two_pass_gen_bridge_3shot_w4"]["mean_ms"] / l_ms, 2),
        "speedup_vs_gq4_mean": round(t_summary["two_pass_gen_query_w4"]["mean_ms"] / l_ms, 2),
        "speedup_vs_gen3_median": round(t_summary["two_pass_gen_bridge_3shot"]["median_ms"] / l_med, 2),
        "speedup_vs_gq4_median": round(t_summary["two_pass_gen_query_w4"]["median_ms"] / l_med, 2),
        "qwen_speed_pass_1.25x_gen3": bool(t_summary["two_pass_gen_bridge_3shot"]["mean_ms"] / l_ms > 1.25) if args.model_tag == "qwen35_4b" else None,
        "qwen_speed_pass_1.50x_gq4": bool(t_summary["two_pass_gen_query_w4"]["mean_ms"] / l_ms > 1.50) if args.model_tag == "qwen35_4b" else None,
    }
    timing_p = out_dir / f"wave3_2wiki_timing_{args.model_tag}.json"
    timing_p.write_text(json.dumps({"model_tag": args.model_tag, "git_sha": git_sha, "timing_500_bs1": t_summary}, indent=2), encoding="utf-8")
    print(f"[WAVE 3 TIMING SAVED] {timing_p}", flush=True)


if __name__ == "__main__":
    main()
