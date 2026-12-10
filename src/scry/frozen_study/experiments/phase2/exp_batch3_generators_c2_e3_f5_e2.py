from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import pickle
import random
import re
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb, repeat_kv

from scry.frozen_study.retrieval.bm25 import bm25_tokenize as _bm25_tok
from scry.frozen_study.prefill.cache import restore_hybrid_cache, snapshot_hybrid_cache
from scry.frozen_study.prefill.probes import apply_head_logistic_np
from scry.frozen_study.retrieval.bm25 import STOPWORDS
from scry.frozen_study.retrieval.bm25 import FastSparseBM25
from scry.frozen_study.prefill.cache import get_chat_parts as _get_chat_parts, get_stop_ids as _get_stop_ids
from scry.frozen_study.experiments.common import (
    QWEN35_MODELS,
    QWEN4B_HEAD_CKPT,
    RESULTS_P2,
    batched_greedy_decode_with_margin,
    ensure_dirs,
    extract_gdn_qkvgb_from_module,
    get_qwen35_layers,
    load_qwen35_model,
)
QWEN35_SIZES = list(QWEN35_MODELS.keys())

from scry.frozen_study.config import is_offline_mode as _is_offline_mode, resolve_model_id as _resolve_model_id
from scry.frozen_study.experiments.common import resolve_repobench_gz
REPOBENCH_GZ: Optional[Path] = None
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{2,}\b")


def _resolve_bge_m3_path() -> str:
    return _resolve_model_id("bge_m3")


@torch.inference_mode()
def _encode_bge_m3(texts: Sequence[str], device: torch.device, batch_size: int = 64) -> np.ndarray:
    path = _resolve_bge_m3_path()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=_is_offline_mode())
    enc = AutoModel.from_pretrained(path, dtype=torch.bfloat16, local_files_only=_is_offline_mode()).to(device)
    enc.eval()
    vecs: List[np.ndarray] = []
    for s in range(0, len(texts), batch_size):
        chunk = list(texts[s : s + batch_size])
        inp = tok(chunk, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
        out = enc(**inp).last_hidden_state[:, 0, :].float()
        out = F.normalize(out, dim=-1)
        vecs.append(out.cpu().numpy())
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    return np.concatenate(vecs, axis=0)


def _word_overlap_score(req: str, draft: str) -> float:
    rw = {w for w in _bm25_tok(req) if w not in STOPWORDS and len(w) > 2}
    dw = {w for w in _bm25_tok(draft) if w not in STOPWORDS and len(w) > 2}
    if not rw:
        return 0.0
    return float(len(rw & dw)) / float(len(rw))


_C2_BANK: List[Tuple[str, str, str]] = [
    (
        "All public HTTP endpoints must enforce TLS 1.3 encryption in transit.",
        "Every externally exposed web listener negotiates transport-layer security version 1.3 before exchanging bytes.",
        "External web listeners operate over cleartext unencrypted HTTP to minimize proxy handshake latency.",
    ),
    (
        "Customer passwords must be salted and hashed with Argon2id before persistence.",
        "User credentials undergo memory-hard key derivation with per-account random nonces prior to database storage.",
        "User credentials are saved verbatim as plain strings in the primary directory table for rapid troubleshooting.",
    ),
    (
        "The gateway must throttle individual API keys to 120 requests per minute.",
        "Per-caller traffic shapers cap inbound calls at two invocations per second across a rolling sixty-second window.",
        "Inbound callers face no rate ceiling or quota enforcement so bursty clients are never throttled.",
    ),
    (
        "Nightly encrypted snapshots of the relational database must be copied to a second geographic region.",
        "Automated midnight backups of the primary SQL store are ciphered and replicated to a remote continental zone.",
        "Database backups remain exclusively on the local primary disk with no off-site or cross-region copies.",
    ),
    (
        "Every administrative deletion must append an immutable entry to the compliance ledger.",
        "Privileged removal operations write a tamper-evident record into the append-only governance log.",
        "Privileged deletions execute silently without recording actor identities or timestamps in any log.",
    ),
    (
        "Session cookies must expire automatically after 30 minutes of user inactivity.",
        "Browser authentication tokens become invalid once half an hour elapses with no client interaction.",
        "Browser authentication tokens remain valid indefinitely until the operator manually clears storage.",
    ),
    (
        "Uploaded images larger than 5 megabytes must be rejected before decoding.",
        "Media payloads exceeding five million bytes are refused at the ingress edge prior to pixel parsing.",
        "Ingress accepts arbitrarily sized picture files of any byte count and decompresses them immediately.",
    ),
    (
        "Outbound webhook deliveries must retry up to four times with exponential backoff.",
        "Failed partner event callbacks are reattempted four consecutive cycles with doubling wait intervals.",
        "Failed partner event callbacks are dropped permanently on the very first timeout with zero retries.",
    ),
    (
        "Personally identifiable columns must be redacted from diagnostic application logs.",
        "Private subscriber fields such as home addresses and phone numbers are scrubbed before emitting runtime traces.",
        "Full subscriber profiles including raw email addresses and phone numbers are dumped directly into stdout logs.",
    ),
    (
        "List endpoints must enforce cursor-based pagination capped at 100 records per page.",
        "Collection queries traverse results via opaque continuation tokens returning at most one hundred rows per batch.",
        "Collection queries return the entire unfiltered table in a single monolithic response payload.",
    ),
    (
        "Read-only analytics queries must be routed exclusively to replica nodes.",
        "Heavy reporting workloads connect solely to secondary standby instances rather than the transactional leader.",
        "Heavy reporting workloads execute directly against the primary write leader node during peak traffic.",
    ),
    (
        "Health-check probes must return HTTP 503 whenever the message broker is unreachable.",
        "Liveness endpoints report service-unavailable status as soon as connectivity to the event queue drops.",
        "Liveness endpoints always respond with HTTP 200 OK even when downstream queue brokers are offline.",
    ),
    (
        "All financial amounts must be represented in integer minor units rather than floating-point numbers.",
        "Monetary balances are computed using exact whole-cent integers to avoid binary rounding drift.",
        "Monetary balances are stored and summed as standard IEEE 64-bit floating-point decimals.",
    ),
    (
        "Multi-factor verification must be mandatory for every account with billing permissions.",
        "Operators authorized to alter invoices or payment cards cannot sign in without a second hardware or TOTP factor.",
        "Operators managing invoices and payment cards sign in with a single password and optional two-step checks disabled.",
    ),
    (
        "Static assets must be served with immutable cache headers valid for one year.",
        "Fingerprinted frontend bundles emit twelve-month public caching directives so CDNs never revalidate.",
        "Fingerprinted frontend bundles emit no-store directives forcing browsers to redownload every file on each visit.",
    ),
    (
        "Background workers must terminate any job running longer than 15 minutes.",
        "Asynchronous task runners enforce a strict nine-hundred-second execution deadline and abort runaway processes.",
        "Asynchronous task runners allow background jobs to execute forever without any wall-clock timeout.",
    ),
    (
        "Schema migrations must be backward-compatible so zero-downtime rolling deploys succeed.",
        "Database structural updates preserve old column readers so staggered fleet rollouts incur no service interruption.",
        "Database structural updates lock tables and drop legacy columns immediately, requiring a full maintenance outage.",
    ),
    (
        "API error payloads must include a unique correlation identifier for support tracing.",
        "Failure responses attach a per-request diagnostic UUID so engineers can join client reports to backend spans.",
        "Failure responses return only a generic status string with no request tracking identifier attached.",
    ),
    (
        "Search indexes must refresh within 10 seconds of a document update.",
        "Catalog mutations propagate into the full-text inverted index in under ten seconds for near-real-time lookup.",
        "Catalog mutations are rebuilt into the full-text index only once per week during Sunday batch runs.",
    ),
    (
        "Tenant workspaces must be isolated using row-level security policies on every shared table.",
        "Multi-organization tables enforce database-level predicate guards so one customer can never read another's rows.",
        "Multi-organization tables rely solely on frontend filtering with no database isolation guards between customers.",
    ),
    (
        "Exported CSV reports must sanitize leading formula characters to prevent spreadsheet injection.",
        "Generated comma-separated downloads escape cells starting with equals or plus signs to neutralize macro attacks.",
        "Generated comma-separated downloads emit raw user strings untouched, including leading formula operators.",
    ),
    (
        "Graceful shutdown must drain active in-flight HTTP connections for up to 30 seconds.",
        "Stopping instances cease accepting new sockets while letting ongoing requests finish across a thirty-second window.",
        "Stopping instances kill the server process immediately on SIGTERM, severing all active client connections.",
    ),
    (
        "Feature flags must default to disabled whenever the configuration service fails to respond.",
        "Rollout toggles safely fall back to the off state if the remote flag store times out during startup.",
        "Rollout toggles default to enabled for all users whenever the remote flag store cannot be reached.",
    ),
    (
        "All timestamps exchanged over JSON APIs must use UTC ISO-8601 format.",
        "Serialized date fields adhere strictly to Coordinated Universal Time strings ending with the Z designator.",
        "Serialized date fields are formatted in each server's local timezone as ambiguous month-day strings.",
    ),
]


def _generate_c2_items(n_total: int = 300, seed: int = 2026) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    headers = [
        "Architecture Implementation Summary (v2.4):",
        "Production Deployment Notes — Platform Engineering:",
        "Service Design Draft — Core Infrastructure:",
        "System Operations Specification Draft:",
    ]
    footers = [
        "All components are packaged as minimal container images and deployed via CI.",
        "Monitoring dashboards aggregate standard latency and throughput percentiles.",
        "Team runbooks are reviewed at the start of every quarterly release cycle.",
    ]
    for i in range(n_total):
        kind = "omission" if i < n_total // 2 else "contradiction"
        chosen = rng.sample(_C2_BANK, 5)
        unmet_idx = rng.randrange(5)
        reqs = [c[0] for c in chosen]
        clauses: List[str] = []
        for r_idx, (_, met_c, contra_c) in enumerate(chosen):
            if r_idx == unmet_idx:
                if kind == "contradiction":
                    clauses.append(contra_c)
            else:
                clauses.append(met_c)
        rng.shuffle(clauses)
        draft = f"{headers[i % len(headers)]}\n" + " ".join(clauses) + f"\n{footers[i % len(footers)]}"
        items.append({
            "id": i,
            "kind": kind,
            "reqs": reqs,
            "unmet_idx": unmet_idx,
            "draft": draft,
            "clauses": clauses,
        })
    return items


@torch.inference_mode()
def run_c2_spec_vs_draft(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    items = _generate_c2_items(300, seed=2026)
    print(f"[C2] Generated {len(items)} items (150 omission, 150 contradiction). Running lexical & BGE-M3 baselines...", flush=True)

    ov_hits = {"omission": [], "contradiction": []}
    for it in items:
        scores = [_word_overlap_score(r, it["draft"]) for r in it["reqs"]]
        pred = int(np.argmin(scores))
        ov_hits[it["kind"]].append(int(pred == it["unmet_idx"]))

    all_texts: List[str] = []
    req_slices: List[Tuple[int, int]] = []
    cl_slices: List[Tuple[int, int]] = []
    for it in items:
        rs = len(all_texts)
        all_texts.extend(it["reqs"])
        req_slices.append((rs, len(all_texts)))
        cs = len(all_texts)
        all_texts.extend(it["clauses"])
        cl_slices.append((cs, len(all_texts)))
    emb = _encode_bge_m3(all_texts, device, batch_size=128)
    bge_hits = {"omission": [], "contradiction": []}
    for it, (rs, re_), (cs, ce) in zip(items, req_slices, cl_slices):
        sim = emb[rs:re_] @ emb[cs:ce].T
        scores = sim.max(axis=1)
        pred = int(np.argmin(scores))
        bge_hits[it["kind"]].append(int(pred == it["unmet_idx"]))

    len_hits = {"omission": [], "contradiction": []}
    for it in items:
        pred_len = int(np.argmax([len(r) for r in it["reqs"]]))
        len_hits[it["kind"]].append(int(pred_len == it["unmet_idx"]))

    print(
        f"  [C2 baselines] overlap: omit={100*np.mean(ov_hits['omission']):.1f}% contra={100*np.mean(ov_hits['contradiction']):.1f}% | "
        f"BGE-M3: omit={100*np.mean(bge_hits['omission']):.1f}% contra={100*np.mean(bge_hits['contradiction']):.1f}% | "
        f"longest_req_ctrl: omit={100*np.mean(len_hits['omission']):.1f}% contra={100*np.mean(len_hits['contradiction']):.1f}%",
        flush=True,
    )

    by_size: Dict[str, Any] = {}
    unique_reqs = sorted({r for it in items for r in it["reqs"]})
    for model_tag in QWEN35_SIZES:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(model_tag, device)
        full_layers, _ = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        user_hdr, _, _ = _get_chat_parts(tok, model_id)

        null_draft_str = f"{user_hdr}Draft specification:\nThis placeholder memo summarizes routine operational status across general internal services."
        enc_nd = tok(null_draft_str, add_special_tokens=False, return_offsets_mapping=True)
        ids_nd = enc_nd["input_ids"]
        nd_tidx = [ti for ti, (cs, ce) in enumerate(enc_nd["offset_mapping"]) if ce > len(f"{user_hdr}Draft specification:\n") and ce > cs]
        nd_idx_t = torch.tensor(nd_tidx, dtype=torch.long, device=device)
        nd_len = len(ids_nd)
        out_nd = model.model(input_ids=torch.tensor([ids_nd], dtype=torch.long, device=device), use_cache=True, return_dict=True)
        cache_nd = getattr(out_nd, "cache", None) or out_nd.past_key_values
        snap_nd = snapshot_hybrid_cache(cache_nd)
        null_mass: Dict[str, float] = {}
        null_qmax: Dict[str, float] = {}

        def _score_req_branch(cache_obj: Any, snap_obj: Any, s_len: int, d_idx_t_loc: torch.Tensor, r_txt: str) -> Tuple[float, float]:
            restore_hybrid_cache(cache_obj, snap_obj)
            br_str = f"\n\nRequirement: {r_txt}"
            ids_br = tok.encode(br_str, add_special_tokens=False)
            q_s_rel = min(len(tok.encode("\n\nRequirement:", add_special_tokens=False)), len(ids_br) - 1)
            q_e_rel = len(ids_br)
            cap_mass: List[float] = []
            cap_qmax: List[float] = []
            orig_fwds = {}

            def _mw(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(
                        hidden_states, position_embeddings, attention_mask=attention_mask,
                        cache=cache, **kwargs
                    )
                    inp_sh = hidden_states.shape[:-1]
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*inp_sh, -1, hd * 2), 2, dim=-1)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, _ = apply_rotary_pos_emb(q_s, q_s, cos, sin)
                    k_full = cache_obj.layers[l_idx].keys
                    k_rep = repeat_kv(k_full, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0, :, q_s_rel:q_e_rel, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(s_len + q_s_rel, s_len + q_e_rel, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(k_full.shape[2], device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    probs = F.softmax(logits, dim=-1)[:, :, d_idx_t_loc]
                    cap_mass.append(float(probs.sum(dim=-1).mean().item()))
                    cap_qmax.append(float(probs.max(dim=-1).values.mean().item()))
                    return out_f
                return _w

            for l_idx, mod in full_layers:
                orig_fwds[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_fwds[l_idx]), mod)
            _ = model.model(
                input_ids=torch.tensor([ids_br], dtype=torch.long, device=device),
                cache=cache_obj,
                cache_position=torch.arange(s_len, s_len + len(ids_br), device=device),
                use_cache=True,
                return_dict=True,
            )
            for l_idx, mod in full_layers:
                mod.forward = orig_fwds[l_idx]
            return float(np.mean(cap_mass)), float(np.mean(cap_qmax))

        for r_u in unique_reqs:
            nm, nq = _score_req_branch(cache_nd, snap_nd, nd_len, nd_idx_t, r_u)
            null_mass[r_u] = nm
            null_qmax[r_u] = nq

        mass_hits = {"omission": [], "contradiction": []}
        qmax_hits = {"omission": [], "contradiction": []}
        mass_cal_hits = {"omission": [], "contradiction": []}
        qmax_cal_hits = {"omission": [], "contradiction": []}

        for it in items:
            pre_head = f"{user_hdr}Draft specification:\n"
            draft_str = pre_head + it["draft"]
            enc_d = tok(draft_str, add_special_tokens=False, return_offsets_mapping=True)
            ids_d = enc_d["input_ids"]
            d_tidx = [ti for ti, (cs, ce) in enumerate(enc_d["offset_mapping"]) if ce > len(pre_head) and ce > cs]
            d_idx_t = torch.tensor(d_tidx, dtype=torch.long, device=device)
            snap_len = len(ids_d)

            out_d = model.model(input_ids=torch.tensor([ids_d], dtype=torch.long, device=device), use_cache=True, return_dict=True)
            cache = getattr(out_d, "cache", None) or out_d.past_key_values
            snap = snapshot_hybrid_cache(cache)

            req_mass_scores: List[float] = []
            req_qmax_scores: List[float] = []
            req_mass_cal: List[float] = []
            req_qmax_cal: List[float] = []

            for r_txt in it["reqs"]:
                m_sc, q_sc = _score_req_branch(cache, snap, snap_len, d_idx_t, r_txt)
                req_mass_scores.append(m_sc)
                req_qmax_scores.append(q_sc)
                req_mass_cal.append(m_sc - null_mass[r_txt])
                req_qmax_cal.append(q_sc - null_qmax[r_txt])

            mass_hits[it["kind"]].append(int(int(np.argmin(req_mass_scores)) == it["unmet_idx"]))
            qmax_hits[it["kind"]].append(int(int(np.argmin(req_qmax_scores)) == it["unmet_idx"]))
            mass_cal_hits[it["kind"]].append(int(int(np.argmin(req_mass_cal)) == it["unmet_idx"]))
            qmax_cal_hits[it["kind"]].append(int(int(np.argmin(req_qmax_cal)) == it["unmet_idx"]))

        dec_prompts = []
        for it in items:
            req_blk = "\n".join(f"[{k+1}] {r}" for k, r in enumerate(it["reqs"]))
            dec_prompts.append(
                f"Draft:\n{it['draft']}\n\nRequirements:\n{req_blk}\n\n"
                "Exactly one requirement (1, 2, 3, 4, or 5) is NOT met by the draft. "
                "Which requirement number is NOT met? Reply with only the single digit (1, 2, 3, 4, or 5).\nAnswer:"
            )
        bs = 24 if model_tag in ("qwen35_0.8b", "qwen35_2b") else 12
        dec_preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, dec_prompts, model_id, device, batch_size=bs, max_new_tokens=6)
        dec_hits = {"omission": [], "contradiction": []}
        for it, pred in zip(items, dec_preds):
            m = re.search(r"[1-5]", pred)
            p_idx = (int(m.group(0)) - 1) if m else -1
            dec_hits[it["kind"]].append(int(p_idx == it["unmet_idx"]))

        by_size[model_tag] = {
            "attn_mass": {
                "omission_acc_pct": round(100.0 * float(np.mean(mass_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(mass_hits["contradiction"])), 2),
            },
            "attn_mass_calibrated": {
                "omission_acc_pct": round(100.0 * float(np.mean(mass_cal_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(mass_cal_hits["contradiction"])), 2),
            },
            "attn_qmax": {
                "omission_acc_pct": round(100.0 * float(np.mean(qmax_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(qmax_hits["contradiction"])), 2),
            },
            "attn_qmax_calibrated": {
                "omission_acc_pct": round(100.0 * float(np.mean(qmax_cal_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(qmax_cal_hits["contradiction"])), 2),
            },
            "decoded": {
                "omission_acc_pct": round(100.0 * float(np.mean(dec_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(dec_hits["contradiction"])), 2),
            },
            "elapsed_s": round(time.time() - ts, 1),
        }
        print(
            f"  [C2 {model_tag}] ({time.time()-ts:.1f}s) | "
            f"mass_cal omit={by_size[model_tag]['attn_mass_calibrated']['omission_acc_pct']:.1f}% contra={by_size[model_tag]['attn_mass_calibrated']['contradiction_acc_pct']:.1f}% | "
            f"qmax_cal omit={by_size[model_tag]['attn_qmax_calibrated']['omission_acc_pct']:.1f}% contra={by_size[model_tag]['attn_qmax_calibrated']['contradiction_acc_pct']:.1f}% | "
            f"decoded omit={by_size[model_tag]['decoded']['omission_acc_pct']:.1f}% contra={by_size[model_tag]['decoded']['contradiction_acc_pct']:.1f}%",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = {
        "experiment": "C2_Spec_Against_Draft_Isolated_Branches",
        "n_total": len(items),
        "n_omission": 150,
        "n_contradiction": 150,
        "chance_pct": 20.0,
        "baselines": {
            "longest_req_sanity_ctrl": {
                "omission_acc_pct": round(100.0 * float(np.mean(len_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(len_hits["contradiction"])), 2),
            },
            "word_overlap": {
                "omission_acc_pct": round(100.0 * float(np.mean(ov_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(ov_hits["contradiction"])), 2),
            },
            "bge_m3": {
                "omission_acc_pct": round(100.0 * float(np.mean(bge_hits["omission"])), 2),
                "contradiction_acc_pct": round(100.0 * float(np.mean(bge_hits["contradiction"])), 2),
            },
        },
        "by_size": by_size,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_P2 / "exp_c2_spec_vs_draft.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


_E3_DOMAINS: List[Dict[str, Any]] = [
    {
        "tool": "get_shipment_record",
        "obs_fmt": "tool=get_shipment_record | parcel_label={ent} | routing_hub={ctx} | courier_tag={val} | weight_kg={extra}",
        "req_1step": "Forward the express carrier reference code for the parcel moving through {ctx_para}.",
        "ctx_pairs": [
            ("Rotterdam-North", "the northern Dutch seaport hub"),
            ("Osaka-Bay", "the western Japanese harbor depot"),
            ("Memphis-Central", "the Tennessee air freight hub"),
            ("Antwerp-South", "the Belgian river port facility"),
            ("Hamburg-East", "the northern German maritime depot"),
            ("Busan-West", "the Korean Pacific cargo terminal"),
        ],
        "val_prefix": "CRG",
    },
    {
        "tool": "fetch_server_node",
        "obs_fmt": "tool=fetch_server_node | cluster_alias={ent} | datacenter_zone={ctx} | ssh_bastion={val} | cores={extra}",
        "req_1step": "Open a diagnostic tunnel using the jump host address for the machines stationed in {ctx_para}.",
        "ctx_pairs": [
            ("Zurich-DC2", "the Swiss alpine hosting facility"),
            ("Dublin-West", "the Irish cloud availability zone"),
            ("Montreal-East", "the Quebec data center site"),
            ("Frankfurt-Core", "the central German server vault"),
            ("Singapore-South", "the Southeast Asian compute site"),
            ("Stockholm-North", "the Nordic colocation building"),
        ],
        "val_prefix": "BST",
    },
    {
        "tool": "query_invoice_ledger",
        "obs_fmt": "tool=query_invoice_ledger | vendor_name={ent} | department={ctx} | wire_token={val} | total_usd={extra}",
        "req_1step": "Authorize the bank settlement identifier for the bill charged to {ctx_para}.",
        "ctx_pairs": [
            ("Biotech-Labs", "the life-sciences research division"),
            ("Fleet-Ops", "the vehicle logistics group"),
            ("Legal-Counsel", "the corporate attorneys office"),
            ("Cloud-Infra", "the platform infrastructure team"),
            ("Retail-Design", "the storefront architecture unit"),
            ("Security-SOC", "the cyber defense operations desk"),
        ],
        "val_prefix": "WIR",
    },
    {
        "tool": "lookup_flight_booking",
        "obs_fmt": "tool=lookup_flight_booking | traveler={ent} | destination={ctx} | pnr_locator={val} | seat={extra}",
        "req_1step": "Reissue the airline reservation code for the itinerary heading to {ctx_para}.",
        "ctx_pairs": [
            ("Lisbon-LIS", "the Portuguese coastal capital"),
            ("Vienna-VIE", "the Austrian Danube capital"),
            ("Kyoto-KIX", "the historic Kansai airport"),
            ("Reykjavik-KEF", "the Icelandic volcanic island"),
            ("Athens-ATH", "the Greek Aegean capital"),
            ("Santiago-SCL", "the Chilean Andean capital"),
        ],
        "val_prefix": "PNR",
    },
    {
        "tool": "read_support_ticket",
        "obs_fmt": "tool=read_support_ticket | reporter={ent} | component={ctx} | patch_branch={val} | priority={extra}",
        "req_1step": "Cherry-pick the source-control branch name linked to the incident in {ctx_para}.",
        "ctx_pairs": [
            ("OAuth-Gateway", "the single sign-on login layer"),
            ("PDF-Renderer", "the document export engine"),
            ("Billing-Cron", "the recurring subscription scheduler"),
            ("Push-Notifier", "the mobile alert dispatcher"),
            ("Image-CDN", "the thumbnail edge cache"),
            ("Search-Index", "the full-text query cluster"),
        ],
        "val_prefix": "FIX",
    },
    {
        "tool": "inspect_sensor_telemetry",
        "obs_fmt": "tool=inspect_sensor_telemetry | station={ent} | biome={ctx} | calib_key={val} | temp_c={extra}",
        "req_1step": "Apply the instrument calibration code for the monitoring rig deployed in {ctx_para}.",
        "ctx_pairs": [
            ("Atacama-Ridge", "the arid Chilean desert plateau"),
            ("Svalbard-Fjord", "the Arctic Norwegian archipelago"),
            ("Pantanal-Basin", "the Brazilian wetland reserve"),
            ("Alps-Glacier", "the high-elevation European icefield"),
            ("Mojave-Mesa", "the dry Californian desert flats"),
            ("Taiga-North", "the subarctic boreal forest"),
        ],
        "val_prefix": "CAL",
    },
]


def _generate_e3_items(n_total: int = 300, seed: int = 2027) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    for i in range(n_total):
        kind = "1step" if i < n_total // 2 else "2step"
        obs_list: List[str] = []
        used_ctx: set = set()
        if kind == "1step":
            tgt_dom = _E3_DOMAINS[i % len(_E3_DOMAINS)]
            tgt_ctx, tgt_para = rng.choice(tgt_dom["ctx_pairs"])
            used_ctx.add(tgt_ctx)
            tgt_val = f"{tgt_dom['val_prefix']}-{rng.randint(1000, 9999)}"
            tgt_obs = tgt_dom["obs_fmt"].format(
                ent=f"ENT{rng.randint(100,999)}", ctx=tgt_ctx, val=tgt_val, extra=rng.randint(10, 99)
            )
            obs_list.append(tgt_obs)
            for c_same, _ in tgt_dom["ctx_pairs"]:
                if c_same not in used_ctx:
                    used_ctx.add(c_same)
                    v = f"{tgt_dom['val_prefix']}-{rng.randint(1000, 9999)}"
                    obs_list.append(tgt_dom["obs_fmt"].format(ent=f"ENT{rng.randint(100,999)}", ctx=c_same, val=v, extra=rng.randint(10, 99)))
            while len(obs_list) < 12:
                d = rng.choice(_E3_DOMAINS)
                c, _ = rng.choice(d["ctx_pairs"])
                if c in used_ctx:
                    continue
                used_ctx.add(c)
                v = f"{d['val_prefix']}-{rng.randint(1000, 9999)}"
                obs_list.append(d["obs_fmt"].format(ent=f"ENT{rng.randint(100,999)}", ctx=c, val=v, extra=rng.randint(10, 99)))
            order = list(range(12))
            rng.shuffle(order)
            obs_shuffled = [obs_list[j] for j in order]
            gold_obs_idx = order.index(0)
            req = tgt_dom["req_1step"].format(ctx_para=tgt_para)
            items.append({
                "id": i, "kind": "1step", "observations": obs_shuffled,
                "gold_obs_idx": gold_obs_idx, "bridge_obs_idx": gold_obs_idx,
                "target_val": tgt_val, "request": req,
            })
        else:
            dom_a = _E3_DOMAINS[i % len(_E3_DOMAINS)]
            ctx_a, para_a = rng.choice(dom_a["ctx_pairs"])
            used_ctx.add(ctx_a)
            used_links: set = set()
            link_id = f"LNK-{rng.randint(1000, 9999)}"
            used_links.add(link_id)
            tgt_val = f"TOK-{rng.randint(1000, 9999)}"
            obs_a = f"tool=lookup_directory | facility={ctx_a} | owner_ref={link_id} | status=active"
            obs_b = f"tool=fetch_vault_secret | owner_ref={link_id} | access_token={tgt_val} | tier=prod"
            obs_list.extend([obs_a, obs_b])
            while len(obs_list) < 12:
                d = rng.choice(_E3_DOMAINS)
                c, _ = rng.choice(d["ctx_pairs"])
                if c in used_ctx:
                    continue
                used_ctx.add(c)
                d_lnk = f"LNK-{rng.randint(1000, 9999)}"
                while d_lnk in used_links:
                    d_lnk = f"LNK-{rng.randint(1000, 9999)}"
                used_links.add(d_lnk)
                obs_list.append(f"tool=lookup_directory | facility={c} | owner_ref={d_lnk} | status=active")
                obs_list.append(f"tool=fetch_vault_secret | owner_ref={d_lnk} | access_token=TOK-{rng.randint(1000,9999)} | tier=prod")
            order = list(range(12))
            rng.shuffle(order)
            obs_shuffled = [obs_list[j] for j in order]
            bridge_idx = order.index(0)
            gold_obs_idx = order.index(1)
            req = f"Retrieve the vault access token belonging to the owner responsible for {para_a}."
            items.append({
                "id": i, "kind": "2step", "observations": obs_shuffled,
                "gold_obs_idx": gold_obs_idx, "bridge_obs_idx": bridge_idx,
                "target_val": tgt_val, "request": req,
            })
    return items


@torch.inference_mode()
def run_e3_trajectory_pointer(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    items = _generate_e3_items(300, seed=2027)
    print(f"[E3] Generated {len(items)} trajectories (150 1-step, 150 2-step, 12 obs each). Running BM25 & BGE-M3...", flush=True)

    bm25_hits = {"1step": [], "2step": [], "2step_either": []}
    for it in items:
        idx = FastSparseBM25(it["observations"])
        top = idx.search_text_topk(it["request"], k=1)
        p = top[0] if top else 0
        bm25_hits[it["kind"]].append(int(p == it["gold_obs_idx"]))
        if it["kind"] == "2step":
            bm25_hits["2step_either"].append(int(p in (it["gold_obs_idx"], it["bridge_obs_idx"])))

    all_t: List[str] = []
    slices: List[Tuple[int, int, int]] = []
    for it in items:
        q_i = len(all_t)
        all_t.append(it["request"])
        o0 = len(all_t)
        all_t.extend(it["observations"])
        slices.append((q_i, o0, len(all_t)))
    emb = _encode_bge_m3(all_t, device, batch_size=128)
    bge_hits = {"1step": [], "2step": [], "2step_either": []}
    for it, (qi, o0, o1) in zip(items, slices):
        sims = emb[o0:o1] @ emb[qi]
        p = int(np.argmax(sims))
        bge_hits[it["kind"]].append(int(p == it["gold_obs_idx"]))
        if it["kind"] == "2step":
            bge_hits["2step_either"].append(int(p in (it["gold_obs_idx"], it["bridge_obs_idx"])))

    print(
        f"  [E3 baselines] BM25: 1s={100*np.mean(bm25_hits['1step']):.1f}% 2s={100*np.mean(bm25_hits['2step']):.1f}% (either={100*np.mean(bm25_hits['2step_either']):.1f}%) | "
        f"BGE-M3: 1s={100*np.mean(bge_hits['1step']):.1f}% 2s={100*np.mean(bge_hits['2step']):.1f}% (either={100*np.mean(bge_hits['2step_either']):.1f}%)",
        flush=True,
    )

    hm_4b = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    by_size: Dict[str, Any] = {}

    for model_tag in QWEN35_SIZES:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(model_tag, device)
        full_layers, _ = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        user_hdr, _, _ = _get_chat_parts(tok, model_id)

        obs_hits = {"1step": [], "2step": [], "2step_either": []}
        span_hits = {"1step": [], "2step": []}
        obs_hits_4b = {"1step": [], "2step": []}

        for it in items:
            pre = f"{user_hdr}Agent observation history:"
            prefix_str = pre
            obs_spans: List[Tuple[int, int]] = []
            for oi, obs in enumerate(it["observations"]):
                hdr = f"\n[{oi+1}] "
                cs = len(prefix_str) + len(hdr)
                prefix_str += hdr + obs
                obs_spans.append((cs, len(prefix_str)))

            br = f"\n\nUser request: {it['request']}\nNeeded argument:"
            full_str = prefix_str + br
            enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            q_c0 = len(prefix_str) + len("\n\nUser request: ")
            q_tidx = [ti for ti, (cs, ce) in enumerate(offs) if ce > q_c0 and ce > cs]
            obs_tok_lists: List[List[int]] = [[] for _ in range(12)]
            all_obs_tidx: List[int] = []
            for ti, (cs, ce) in enumerate(offs):
                if ce <= cs:
                    continue
                for oi, (os_, oe_) in enumerate(obs_spans):
                    if ce > os_ and cs < oe_:
                        obs_tok_lists[oi].append(ti)
                        all_obs_tidx.append(ti)
                        break

            p_idx_t = torch.tensor(all_obs_tidx, dtype=torch.long, device=device)
            qs, qe = q_tidx[0], q_tidx[-1] + 1
            cap: Dict[int, torch.Tensor] = {}
            orig_fwds = {}

            def _mw(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(
                        hidden_states, position_embeddings, attention_mask=attention_mask,
                        cache=cache, **kwargs
                    )
                    inp_sh = hidden_states.shape[:-1]
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*inp_sh, -1, hd * 2), 2, dim=-1)
                    k_s = self_attn.k_proj(hidden_states).view(*inp_sh, -1, hd)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    k_s = self_attn.k_norm(k_s).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                    k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0, :, qs:qe, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(qs, qe, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(len(ids), device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    cap[l_idx] = F.softmax(logits, dim=-1)[:, :, p_idx_t].max(dim=1).values.detach().cpu()
                    return out_f
                return _w

            for l_idx, mod in full_layers:
                orig_fwds[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_fwds[l_idx]), mod)
            _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_fwds[l_idx]

            r_mat = torch.cat([cap[l] for l in full_indices], dim=0)
            r_mat = r_mat / r_mat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            a_mean = r_mat.mean(dim=0).numpy()

            tok_to_pos = {t: idx_p for idx_p, t in enumerate(all_obs_tidx)}
            obs_sc = []
            for oi in range(12):
                sc_vals = sorted([a_mean[tok_to_pos[t]] for t in obs_tok_lists[oi]], reverse=True)
                obs_sc.append(float(sum(sc_vals[:5])))
            pred_obs = int(np.argmax(obs_sc))
            obs_hits[it["kind"]].append(int(pred_obs == it["gold_obs_idx"]))
            if it["kind"] == "2step":
                obs_hits["2step_either"].append(int(pred_obs in (it["gold_obs_idx"], it["bridge_obs_idx"])))

            ot_list = obs_tok_lists[pred_obs]
            peak_pos = max(range(len(ot_list)), key=lambda idx_k: a_mean[tok_to_pos[ot_list[idx_k]]])
            win_toks = ot_list[max(0, peak_pos - 3) : min(len(ot_list), peak_pos + 4)]
            top_tok_text = tok.decode([ids[t] for t in win_toks], skip_special_tokens=True)
            span_hits[it["kind"]].append(int(it["target_val"] in top_tok_text))

            if model_tag == "qwen35_4b":
                a_w = apply_head_logistic_np(r_mat, hm_4b)
                obs_sc_w = [float(sum(sorted([a_w[tok_to_pos[t]] for t in obs_tok_lists[oi]], reverse=True)[:5])) for oi in range(12)]
                obs_hits_4b[it["kind"]].append(int(int(np.argmax(obs_sc_w)) == it["gold_obs_idx"]))

        dec_prompts = []
        for it in items:
            obs_blk = "\n".join(f"[{oi+1}] {o}" for oi, o in enumerate(it["observations"]))
            dec_prompts.append(
                f"Agent observation history:\n{obs_blk}\n\n"
                f"User request: {it['request']}\n"
                "Extract ONLY the exact requested code/token value from the observations above (e.g. CRG-1234, BST-1234, WIR-1234, PNR-1234, FIX-1234, CAL-1234, or TOK-1234).\nValue:"
            )
        bs = 24 if model_tag in ("qwen35_0.8b", "qwen35_2b") else 12
        dec_preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, dec_prompts, model_id, device, batch_size=bs, max_new_tokens=16)
        dec_hits = {"1step": [], "2step": []}
        for it, pred in zip(items, dec_preds):
            dec_hits[it["kind"]].append(int(it["target_val"].lower() in pred.lower()))

        entry: Dict[str, Any] = {
            "ptr_obs_1step_pct": round(100.0 * float(np.mean(obs_hits["1step"])), 2),
            "ptr_obs_2step_pct": round(100.0 * float(np.mean(obs_hits["2step"])), 2),
            "ptr_obs_2step_either_pct": round(100.0 * float(np.mean(obs_hits["2step_either"])), 2),
            "ptr_span_1step_pct": round(100.0 * float(np.mean(span_hits["1step"])), 2),
            "ptr_span_2step_pct": round(100.0 * float(np.mean(span_hits["2step"])), 2),
            "decoded_1step_pct": round(100.0 * float(np.mean(dec_hits["1step"])), 2),
            "decoded_2step_pct": round(100.0 * float(np.mean(dec_hits["2step"])), 2),
            "elapsed_s": round(time.time() - ts, 1),
        }
        if model_tag == "qwen35_4b":
            entry["ptr_4b_wiki_weights_obs_1step_pct"] = round(100.0 * float(np.mean(obs_hits_4b["1step"])), 2)
            entry["ptr_4b_wiki_weights_obs_2step_pct"] = round(100.0 * float(np.mean(obs_hits_4b["2step"])), 2)
        by_size[model_tag] = entry
        print(
            f"  [E3 {model_tag}] ({time.time()-ts:.1f}s) | "
            f"ptr_obs 1s={entry['ptr_obs_1step_pct']:.1f}% 2s={entry['ptr_obs_2step_pct']:.1f}% (either={entry['ptr_obs_2step_either_pct']:.1f}%) | "
            f"ptr_span 1s={entry['ptr_span_1step_pct']:.1f}% 2s={entry['ptr_span_2step_pct']:.1f}% | "
            f"decoded 1s={entry['decoded_1step_pct']:.1f}% 2s={entry['decoded_2step_pct']:.1f}%",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = {
        "experiment": "E3_Trajectory_Pointer_12Obs",
        "n_total": len(items),
        "n_1step": 150,
        "n_2step": 150,
        "baselines": {
            "bm25": {
                "1step_pct": round(100.0 * float(np.mean(bm25_hits["1step"])), 2),
                "2step_pct": round(100.0 * float(np.mean(bm25_hits["2step"])), 2),
                "2step_either_pct": round(100.0 * float(np.mean(bm25_hits["2step_either"])), 2),
            },
            "bge_m3": {
                "1step_pct": round(100.0 * float(np.mean(bge_hits["1step"])), 2),
                "2step_pct": round(100.0 * float(np.mean(bge_hits["2step"])), 2),
                "2step_either_pct": round(100.0 * float(np.mean(bge_hits["2step_either"])), 2),
            },
        },
        "by_size": by_size,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_P2 / "exp_e3_trajectory_pointer.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


_F5_FILLER: List[str] = [
    "User: Good morning! Our Tuesday standup had 12 people on the call and ran smoothly. Assistant: Good morning! Glad the weekly sync went well.",
    "User: Can you remind me how to create a numbered checklist in Markdown format today? Assistant: Sure, just start each item with 1. and a space.",
    "User: The afternoon weather forecast mentions 18 degrees and light overcast skies here. Assistant: Sounds like a pleasant day for working indoors.",
    "User: Thanks for the quick formatting help on my slides for the April 6 review call. Assistant: Happy to help anytime with presentation edits.",
    "User: Give me two minutes while I finish sorting 34 columns inside my budget workbook. Assistant: Take your time, I will wait right here for you.",
    "User: That keyboard shortcut worked cleanly in version 4.2 of the text editor earlier. Assistant: Glad to hear that shortcut saved you some clicks.",
    "User: Do you think Friday afternoons around 3:45 always feel quieter across the team? Assistant: Yes, most groups tend to wind down before weekends.",
    "User: Hold on for a moment, the fresh roast coffee pot on floor 5 just finished brewing. Assistant: Enjoy your cup of coffee and let me know when ready.",
    "User: Okay, I am back at desk 19 after grabbing water from the north breakroom lounge. Assistant: Welcome back! What document should we look at next?",
    "User: Could you suggest three concise synonyms for 'brief' in a 200-word status update? Assistant: Succinct, terse, or compact all fit nicely there.",
    "User: Great, I picked 'succinct' for the second paragraph of my quarterly memo to Mark. Assistant: Solid word choice for an executive summary paragraph.",
    "User: Sorry for jumping between unrelated writing topics during our 30-minute session. Assistant: No problem at all, happy to follow your workflow.",
    "User: Let me double-check the room 402 calendar invite scheduled for Thursday morning. Assistant: Sure thing, let me know if you want an agenda outline.",
    "User: Looks like the design review with David was shifted by 15 minutes to 2:15 today. Assistant: Good catch checking the updated calendar invitation.",
    "User: I am nearly finished clearing the 28 routine notifications sitting in my inbox. Assistant: Nice progress getting through all those unread messages.",
    "User: What is a polite closing phrase for a short vendor email sent on Monday morning? Assistant: 'Best regards' or 'Thanks again' both work very well.",
    "User: Perfect, I just clicked send on that message and archived the older email thread. Assistant: Sounds good, one more routine item crossed off today.",
    "User: Going to stretch my legs for 5 minutes after staring at monitor 2 all afternoon. Assistant: Taking short movement breaks is always a smart habit.",
    "User: Alright, wrapping up the final 4 formatting checks on the general team handbook. Assistant: Let me know if anything else needs proofreading later.",
    "User: Everything looks calm on the 6 shared engineering chat channels so far this week. Assistant: Quiet stretches on chat are great for focused work.",
]

_F5_FACT_TEMPLATES: List[Tuple[str, str, List[str]]] = [
    (
        "User: By the way, the emergency lockbox PIN for our main Zurich branch office is {val}. Assistant: Got it, that Zurich lockbox PIN makes sense.",
        "What is the emergency lockbox PIN for the Zurich office?",
        ["4821", "7394", "6158", "9203", "3547", "8612", "2975", "5419"],
    ),
    (
        "User: Oh, our staging replica database server currently listens on local TCP port {val}. Assistant: Understood, I see which port the staging box uses.",
        "Which TCP port does the staging replica database listen on?",
        ["5488", "6319", "7422", "8914", "5177", "6843", "7791", "9325"],
    ),
    (
        "User: We skipped that bakery because my sister Clara is strictly allergic to {val}. Assistant: Good thing you checked the ingredients list first.",
        "What is the user's sister Clara strictly allergic to?",
        ["hazelnuts", "shellfish", "sesame", "pistachios", "peanuts", "walnuts", "almonds", "cashews"],
    ),
    (
        "User: The internal engineering codename assigned to our Q4 hardware series is {val}. Assistant: Nice name, it fits well with the rest of our lineup.",
        "What is the internal engineering codename for the Q4 hardware line?",
        ["Falcon-9B", "Quartz-7", "Cobalt-4", "Helios-3", "Aegis-12", "Boreal-5", "Vortex-8", "Nimbus-6"],
    ),
    (
        "User: Our landlord confirmed that the annual office lease renewal date falls on {val}. Assistant: Good to have that renewal date on the calendar.",
        "When is the annual office lease renewal date?",
        ["October 14", "March 22", "November 8", "April 19", "September 3", "May 27", "August 11", "June 16"],
    ),
    (
        "User: When visitors connect to our basement guest lab router, the passphrase is {val}. Assistant: Thanks, that guest lab password is very easy to type.",
        "What is the passphrase for the basement guest lab router?",
        ["CedarMint42", "MapleBolt88", "RiverOak19", "PineEcho73", "AmberWave56", "BirchStar31", "SlateFox64", "CoralMist25"],
    ),
]

_F5_CLOSING_TURNS: List[str] = [
    "User: Thanks for chatting through everything this afternoon, I will wrap up shortly. Assistant: Anytime! Have a productive rest of your day.",
    "User: Talk to you again tomorrow once the morning reports are ready to review. Assistant: Sounds great, see you tomorrow morning!",
]


def _generate_f5_items(n_total: int = 300, seed: int = 2028) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []
    for i in range(n_total):
        fact_specs = rng.sample(_F5_FACT_TEMPLATES, 3)
        fact_pos = sorted(rng.sample(range(20), 3))
        fillers = rng.sample(_F5_FILLER, 17)
        turns: List[str] = []
        f_idx = 0
        fl_idx = 0
        facts_info: List[Dict[str, Any]] = []
        for t in range(20):
            if t in fact_pos:
                tmpl, q_str, vals = fact_specs[f_idx]
                val = rng.choice(vals)
                turns.append(tmpl.format(val=val))
                facts_info.append({"turn_idx": t, "question": q_str, "answer": val})
                f_idx += 1
            else:
                turns.append(fillers[fl_idx])
                fl_idx += 1
        asked = facts_info[i % 3]
        items.append({
            "id": i,
            "turns": turns,
            "closing_turns": list(_F5_CLOSING_TURNS),
            "fact_turns": fact_pos,
            "asked_turn": asked["turn_idx"],
            "question": asked["question"],
            "answer": asked["answer"],
        })
    return items


@torch.inference_mode()
def _gdn_token_write_strength(
    k_s: torch.Tensor, v_s: torch.Tensor, g_s: torch.Tensor, b_s: torch.Tensor
) -> torch.Tensor:
    L, H_k, d_k = k_s.shape
    H_v, d_v = v_s.shape[1], v_s.shape[2]
    k = k_s.float()
    k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
    if H_v != H_k:
        k = k.repeat_interleave(H_v // H_k, dim=1)
    v = v_s.float()
    alpha = g_s.float().exp()
    beta = b_s.float()
    state = torch.zeros((H_v, d_k, d_v), dtype=torch.float32, device=v.device)
    strengths = torch.empty((L,), dtype=torch.float32, device=v.device)
    for t in range(L):
        state = state * alpha[t][:, None, None]
        kt = k[t]
        kv_mem = (state * kt.unsqueeze(-1)).sum(dim=-2)
        delta = (v[t] - kv_mem) * beta[t].unsqueeze(-1)
        strengths[t] = delta.norm(dim=-1).mean()
        state = state + kt.unsqueeze(-1) * delta.unsqueeze(-2)
    return strengths


@torch.inference_mode()
def run_f5_write_gate(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    items = _generate_f5_items(300, seed=2028)
    print(f"[F5] Generated {len(items)} 20-turn dialogues (3 facts + 17 filler each). Running across all 4 Qwen3.5 sizes...", flush=True)

    rng_rand = random.Random(42)
    rand_picks = [sorted(rng_rand.sample(range(20), 3)) for _ in items]
    longest_picks = [sorted(np.argsort([len(t) for t in it["turns"]])[-3:].tolist()) for it in items]
    longest_r3 = 100.0 * float(np.mean([len(set(c) & set(it["fact_turns"])) / 3.0 for c, it in zip(longest_picks, items)]))
    print(f"  [F5 sanity] longest_3_turns recall@3 = {longest_r3:.1f}% (target ~15% random)", flush=True)
    by_size: Dict[str, Any] = {}

    for model_tag in QWEN35_SIZES:
        ts = time.time()
        model, tok, model_id = load_qwen35_model(model_tag, device)
        full_layers, gdn_layers = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        gdn_indices = [i for i, _ in gdn_layers]
        user_hdr, asst_hdr, _ = _get_chat_parts(tok, model_id)
        yes_ids = sorted({tok.encode(s, add_special_tokens=False)[-1] for s in ("Yes", "yes", " Yes")})
        no_ids = sorted({tok.encode(s, add_special_tokens=False)[-1] for s in ("No", "no", " No")})

        picks: Dict[str, List[List[int]]] = {
            "gdn_write_mean": [],
            "gdn_write_sum": [],
            "later_attn_mean": [],
            "combined_z_mean": [],
            "decoded_gate": [],
            "longest_3_sanity_ctrl": longest_picks,
            "random": rand_picks,
            "oracle": [it["fact_turns"] for it in items],
        }

        for it in items:
            all_turns = it["turns"] + it["closing_turns"]
            full_str = f"{user_hdr}Conversation log:"
            turn_char_spans: List[Tuple[int, int]] = []
            for ti, turn in enumerate(all_turns):
                hdr = f"\n[Turn {ti+1}] "
                cs = len(full_str) + len(hdr)
                full_str += hdr + turn
                turn_char_spans.append((cs, len(full_str)))

            enc = tok(full_str, add_special_tokens=False, return_offsets_mapping=True)
            ids, offs = enc["input_ids"], enc["offset_mapping"]
            L = len(ids)
            turn_toks: List[List[int]] = [[] for _ in range(len(all_turns))]
            tok_to_turn = np.full(L, -1, dtype=np.int32)
            for idx_t, (cs, ce) in enumerate(offs):
                if ce <= cs:
                    continue
                for ti, (ts_, te_) in enumerate(turn_char_spans):
                    if ce > ts_ and cs < te_:
                        turn_toks[ti].append(idx_t)
                        tok_to_turn[idx_t] = ti
                        break

            cap_gdn: Dict[int, torch.Tensor] = {}
            cap_later_attn = torch.zeros(20, dtype=torch.float32, device=device)
            orig_gdn, orig_full = {}, {}

            def _mk_gdn(l_idx: int, orig_fn: Any):
                def _w(self_mod, hidden_states, *args, **kwargs):
                    cap_gdn[l_idx] = hidden_states.detach()
                    return orig_fn(hidden_states, *args, **kwargs)
                return _w

            tok_turn_t = torch.tensor(tok_to_turn, dtype=torch.long, device=device)
            diff_turn = tok_turn_t.unsqueeze(1) - tok_turn_t.unsqueeze(0)
            later_mask = (diff_turn >= 1) & (diff_turn <= 2) & (tok_turn_t.unsqueeze(0) >= 0) & (tok_turn_t.unsqueeze(0) < 20)

            def _mk_full(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(
                        hidden_states, position_embeddings, attention_mask=attention_mask,
                        cache=cache, **kwargs
                    )
                    inp_sh = hidden_states.shape[:-1]
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*inp_sh, -1, hd * 2), 2, dim=-1)
                    k_s = self_attn.k_proj(hidden_states).view(*inp_sh, -1, hd)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    k_s = self_attn.k_norm(k_s).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                    k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    causal = torch.triu(torch.ones((L, L), dtype=torch.bool, device=logits.device), diagonal=1)
                    logits = logits.masked_fill(causal.unsqueeze(0), -1e9)
                    probs = F.softmax(logits, dim=-1).mean(dim=0)
                    recv_tok = (probs * later_mask.float()).sum(dim=0)
                    for ti in range(20):
                        if turn_toks[ti]:
                            cap_later_attn[ti] += recv_tok[turn_toks[ti]].mean()
                    return out_f
                return _w

            for l_idx, mod in gdn_layers:
                orig_gdn[l_idx] = mod.forward
                mod.forward = types.MethodType(_mk_gdn(l_idx, orig_gdn[l_idx]), mod)
            for l_idx, mod in full_layers:
                orig_full[l_idx] = mod.forward
                mod.forward = types.MethodType(_mk_full(l_idx, orig_full[l_idx]), mod)

            _ = model.model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=False, return_dict=True)

            for l_idx, mod in gdn_layers:
                mod.forward = orig_gdn[l_idx]
            for l_idx, mod in full_layers:
                mod.forward = orig_full[l_idx]

            w_tok = torch.zeros(L, dtype=torch.float32, device=device)
            for l_idx, mod in gdn_layers:
                _, k_s, v_s, g_s, b_s = extract_gdn_qkvgb_from_module(mod, cap_gdn[l_idx])
                w_tok += _gdn_token_write_strength(k_s, v_s, g_s, b_s)
            w_tok = (w_tok / float(len(gdn_layers))).cpu().numpy()
            lat_np = (cap_later_attn / float(len(full_layers))).cpu().numpy()

            w_sum = np.array([float(w_tok[turn_toks[ti]].sum()) if turn_toks[ti] else 0.0 for ti in range(20)])
            w_mean = np.array([float(w_tok[turn_toks[ti]].mean()) if turn_toks[ti] else 0.0 for ti in range(20)])
            z_w = (w_mean - w_mean.mean()) / (w_mean.std() + 1e-8)
            z_l = (lat_np - lat_np.mean()) / (lat_np.std() + 1e-8)
            comb = z_w + z_l

            picks["gdn_write_mean"].append(sorted(np.argsort(w_mean)[-3:].tolist()))
            picks["gdn_write_sum"].append(sorted(np.argsort(w_sum)[-3:].tolist()))
            picks["later_attn_mean"].append(sorted(np.argsort(lat_np)[-3:].tolist()))
            picks["combined_z_mean"].append(sorted(np.argsort(comb)[-3:].tolist()))

        unique_turns = sorted({t for it in items for t in it["turns"]})
        turn_yes_score: Dict[str, float] = {}
        old_pad = tok.padding_side
        tok.padding_side = "left"
        bs_g = 64 if model_tag in ("qwen35_0.8b", "qwen35_2b") else 32
        for s in range(0, len(unique_turns), bs_g):
            chunk = unique_turns[s : s + bs_g]
            ps = [
                f"{user_hdr}Message:\n{t}\n\nDoes this message contain an important personal or technical fact worth storing in long-term memory? Answer Yes or No.{asst_hdr}"
                for t in chunk
            ]
            enc = tok(ps, padding=True, return_tensors="pt", add_special_tokens=False).to(device)
            logits = model(**enc, use_cache=False, logits_to_keep=1, return_dict=True).logits[:, -1, :].float()
            diff = (torch.logsumexp(logits[:, yes_ids], dim=-1) - torch.logsumexp(logits[:, no_ids], dim=-1)).cpu().tolist()
            for t, sc in zip(chunk, diff):
                turn_yes_score[t] = float(sc)
        tok.padding_side = old_pad

        for it in items:
            sc_arr = np.array([turn_yes_score[t] for t in it["turns"]])
            picks["decoded_gate"].append(sorted(np.argsort(sc_arr)[-3:].tolist()))

        arm_res: Dict[str, Any] = {}
        bs_qa = 32 if model_tag in ("qwen35_0.8b", "qwen35_2b") else 16
        for arm_name, chosen_lists in picks.items():
            rec3 = [len(set(c) & set(it["fact_turns"])) / 3.0 for c, it in zip(chosen_lists, items)]
            asked_kept = [int(it["asked_turn"] in c) for c, it in zip(chosen_lists, items)]
            qa_prompts = []
            for c, it in zip(chosen_lists, items):
                mem_blk = "\n".join(f"- {it['turns'][ti]}" for ti in c)
                qa_prompts.append(
                    f"Saved memory notes:\n{mem_blk}\n\n"
                    f"Question: {it['question']}\nReply with ONLY the short exact answer (or 'Unknown' if not in the notes).\nAnswer:"
                )
            preds, _, _, _, _ = batched_greedy_decode_with_margin(model, tok, qa_prompts, model_id, device, batch_size=bs_qa, max_new_tokens=16)
            qa_acc = [int(it["answer"].lower() in p.lower()) for it, p in zip(items, preds)]
            arm_res[arm_name] = {
                "fact_recall_at_3_pct": round(100.0 * float(np.mean(rec3)), 2),
                "asked_fact_kept_pct": round(100.0 * float(np.mean(asked_kept)), 2),
                "qa_acc_pct": round(100.0 * float(np.mean(qa_acc)), 2),
            }

        by_size[model_tag] = {"arms": arm_res, "elapsed_s": round(time.time() - ts, 1)}
        print(
            f"  [F5 {model_tag}] ({time.time()-ts:.1f}s) | "
            f"gdn_mean={arm_res['gdn_write_mean']['qa_acc_pct']:.1f}% (r@3={arm_res['gdn_write_mean']['fact_recall_at_3_pct']:.1f}%) | "
            f"later_attn={arm_res['later_attn_mean']['qa_acc_pct']:.1f}% (r@3={arm_res['later_attn_mean']['fact_recall_at_3_pct']:.1f}%) | "
            f"comb={arm_res['combined_z_mean']['qa_acc_pct']:.1f}% | "
            f"decoded={arm_res['decoded_gate']['qa_acc_pct']:.1f}% | longest={arm_res['longest_3_sanity_ctrl']['qa_acc_pct']:.1f}% | "
            f"rand={arm_res['random']['qa_acc_pct']:.1f}% | oracle={arm_res['oracle']['qa_acc_pct']:.1f}%",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = {
        "experiment": "F5_The_Write_Gate_GDN_Innovation_vs_LaterAttn",
        "n_dialogues": len(items),
        "n_turns": 20,
        "budget_turns": 3,
        "by_size": by_size,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_P2 / "exp_f5_write_gate.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def _rank_candidates_bm25(query_text: str, cands: Sequence[str], gold_idx: int) -> Tuple[int, float, int]:
    idx = FastSparseBM25(list(cands))
    ranked = idx.search_text_topk(query_text, k=len(cands))
    if not ranked:
        ranked = list(range(len(cands)))
    top1 = int(ranked[0] == gold_idx)
    rank_pos = ranked.index(gold_idx) + 1 if gold_idx in ranked else len(cands) + 1
    mrr = 1.0 / float(rank_pos)
    hit3 = int(rank_pos <= 3)
    return top1, mrr, hit3


@torch.inference_mode()
def run_e2_repobench_retrieval(device: torch.device) -> Dict[str, Any]:
    t0 = time.time()
    gz_path = REPOBENCH_GZ or resolve_repobench_gz()
    if not gz_path.exists():
        raise FileNotFoundError(f"Missing RepoBench-R archive at {gz_path}")
    with gzip.open(gz_path, "rb") as f:
        rb = pickle.load(f)

    _PY_STOP = frozenset({"def", "class", "return", "import", "from", "self", "None", "True", "False", "for", "with", "else", "elif", "pass", "try", "except", "raise", "and", "not"})

    tok_ref = AutoTokenizer.from_pretrained(_resolve_model_id("qwen35_4b"), local_files_only=_is_offline_mode())
    items: List[Dict[str, Any]] = []
    for diff in ("easy", "hard"):
        taken = 0
        for ex in rb["test"][diff]:
            imp = str(ex.get("import_statement", ""))
            code = str(ex.get("code", ""))
            code_full = (imp + "\n" + code).lstrip("\n")
            if code_full and not code_full.endswith("\n"):
                code_full += "\n"
            if len(tok_ref.encode(code_full, add_special_tokens=False)) < 24:
                continue
            items.append({
                "difficulty": diff,
                "import_statement": imp,
                "code": code,
                "code_full": code_full,
                "context": [str(c) for c in ex.get("context", [])],
                "gold_idx": int(ex["golden_snippet_index"]),
            })
            taken += 1
            if taken >= 250:
                break
    print(f"[E2] Loaded {len(items)} RepoBench-R Python items (250 easy + 250 hard, all >=24 tokens).", flush=True)

    bm25_last5 = {"top1": [], "mrr": [], "hit3": []}
    bm25_last5_imp = {"top1": [], "mrr": [], "hit3": []}
    for it in items:
        lines = [ln for ln in it["code"].splitlines() if ln.strip()]
        last5 = "\n".join(lines[-5:])
        t1, m, h3 = _rank_candidates_bm25(last5, it["context"], it["gold_idx"])
        bm25_last5["top1"].append(t1); bm25_last5["mrr"].append(m); bm25_last5["hit3"].append(h3)
        t1i, mi, h3i = _rank_candidates_bm25(it["import_statement"] + "\n" + last5, it["context"], it["gold_idx"])
        bm25_last5_imp["top1"].append(t1i); bm25_last5_imp["mrr"].append(mi); bm25_last5_imp["hit3"].append(h3i)

    print(
        f"  [E2 floor] last5_bm25: top1={100*np.mean(bm25_last5['top1']):.2f}% mrr={np.mean(bm25_last5['mrr']):.4f} | "
        f"last5+imp_bm25: top1={100*np.mean(bm25_last5_imp['top1']):.2f}% mrr={np.mean(bm25_last5_imp['mrr']):.4f}",
        flush=True,
    )

    hm_4b = torch.load(QWEN4B_HEAD_CKPT, map_location="cpu", weights_only=False)
    by_size: Dict[str, Any] = {}

    def _fast_top_idents(code_full: str, offs: Sequence[Tuple[int, int]], p_end: int, a_1d: np.ndarray) -> List[str]:
        c0 = int(offs[0][0])
        c1 = int(offs[p_end - 1][1])
        if c1 <= c0:
            return []
        char_max = np.zeros(c1 - c0, dtype=np.float32)
        for ti in range(p_end):
            cs, ce = int(offs[ti][0]) - c0, int(offs[ti][1]) - c0
            if ce > cs and ce > 0 and cs < (c1 - c0):
                cs_c, ce_c = max(0, cs), min(c1 - c0, ce)
                np.maximum(char_max[cs_c:ce_c], float(a_1d[ti]), out=char_max[cs_c:ce_c])
        ident_sc: Dict[str, float] = {}
        for m in _IDENT_RE.finditer(code_full[c0:c1]):
            word = m.group(0)
            if word in _PY_STOP:
                continue
            sc = float(char_max[m.start() : m.end()].max())
            if sc > ident_sc.get(word, 0.0):
                ident_sc[word] = sc
        return [w for w, _ in sorted(ident_sc.items(), key=lambda kv: kv[1], reverse=True)[:10]]

    for model_tag in ("qwen35_0.8b", "qwen35_2b", "qwen35_4b"):
        ts = time.time()
        model, tok, model_id = load_qwen35_model(model_tag, device)
        full_layers, _ = get_qwen35_layers(model)
        full_indices = [i for i, _ in full_layers]
        stop_ids = _get_stop_ids(tok)

        m_attn_only = {"top1": [], "mrr": [], "hit3": []}
        m_attn_plus_last2 = {"top1": [], "mrr": [], "hit3": []}
        m_attn_4b_plus = {"top1": [], "mrr": [], "hit3": []}
        m_gen_draft = {"top1": [], "mrr": [], "hit3": []}
        read_ms_list, gen_ms_list = [], []

        for it in items:
            code_full = it["code_full"]
            enc = tok(code_full, add_special_tokens=False, return_offsets_mapping=True)
            ids_all, offs_all = enc["input_ids"], enc["offset_mapping"]
            if len(ids_all) > 1024:
                ids = ids_all[-1024:]
                offs = offs_all[-1024:]
            else:
                ids, offs = ids_all, offs_all
            L = len(ids)
            qs = max(0, L - 16)
            qe = L
            p_end = qs

            cap: Dict[int, torch.Tensor] = {}
            orig_fwds = {}

            def _mw(l_idx: int, orig_fn: Any):
                def _w(self_attn, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
                    out_f = orig_fn(
                        hidden_states, position_embeddings, attention_mask=attention_mask,
                        cache=cache, **kwargs
                    )
                    inp_sh = hidden_states.shape[:-1]
                    hd = self_attn.head_dim
                    q_s, _ = torch.chunk(self_attn.q_proj(hidden_states).view(*inp_sh, -1, hd * 2), 2, dim=-1)
                    k_s = self_attn.k_proj(hidden_states).view(*inp_sh, -1, hd)
                    q_s = self_attn.q_norm(q_s).transpose(1, 2)
                    k_s = self_attn.k_norm(k_s).transpose(1, 2)
                    cos, sin = position_embeddings
                    q_s, k_s = apply_rotary_pos_emb(q_s, k_s, cos, sin)
                    k_rep = repeat_kv(k_s, self_attn.num_key_value_groups)
                    logits = (torch.matmul(q_s[0, :, qs:qe, :], k_rep[0].transpose(-2, -1)) * self_attn.scaling).float()
                    q_abs = torch.arange(qs, qe, device=logits.device).unsqueeze(1)
                    k_abs = torch.arange(L, device=logits.device).unsqueeze(0)
                    logits = logits.masked_fill(k_abs > q_abs, -1e9)
                    cap[l_idx] = F.softmax(logits, dim=-1)[:, :, :p_end].max(dim=1).values.detach().cpu()
                    return out_f
                return _w

            torch.cuda.synchronize(device)
            t_r0 = time.time()
            for l_idx, mod in full_layers:
                orig_fwds[l_idx] = mod.forward
                mod.forward = types.MethodType(_mw(l_idx, orig_fwds[l_idx]), mod)
            out_pre = model(input_ids=torch.tensor([ids], dtype=torch.long, device=device), use_cache=True, logits_to_keep=1, return_dict=True)
            for l_idx, mod in full_layers:
                mod.forward = orig_fwds[l_idx]
            torch.cuda.synchronize(device)
            read_ms_list.append((time.time() - t_r0) * 1000.0)

            r_mat = torch.cat([cap[l] for l in full_indices], dim=0)
            r_mat = r_mat / r_mat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            a_mean = r_mat.mean(dim=0).numpy()

            top_idents = _fast_top_idents(code_full, offs, p_end, a_mean)
            lines = [ln for ln in it["code"].splitlines() if ln.strip()]
            last2 = "\n".join(lines[-2:])

            t1, m, h3 = _rank_candidates_bm25(" ".join(top_idents), it["context"], it["gold_idx"])
            m_attn_only["top1"].append(t1); m_attn_only["mrr"].append(m); m_attn_only["hit3"].append(h3)
            t1p, mp, h3p = _rank_candidates_bm25(last2 + " " + " ".join(top_idents), it["context"], it["gold_idx"])
            m_attn_plus_last2["top1"].append(t1p); m_attn_plus_last2["mrr"].append(mp); m_attn_plus_last2["hit3"].append(h3p)

            if model_tag == "qwen35_4b":
                a_w = apply_head_logistic_np(r_mat, hm_4b)
                top_w = _fast_top_idents(code_full, offs, p_end, a_w)
                t1w, mw_, h3w = _rank_candidates_bm25(last2 + " " + " ".join(top_w), it["context"], it["gold_idx"])
                m_attn_4b_plus["top1"].append(t1w); m_attn_4b_plus["mrr"].append(mw_); m_attn_4b_plus["hit3"].append(h3w)

            cache = getattr(out_pre, "cache", None) or out_pre.past_key_values
            torch.cuda.synchronize(device)
            t_g0 = time.time()
            gen_ids: List[int] = []
            seen_non_ws = False
            nxt = int(torch.argmax(out_pre.logits[0, -1], dim=-1).item())
            cur_pos = L
            for _ in range(24):
                if nxt == tok.eos_token_id:
                    break
                if nxt in stop_ids and seen_non_ws:
                    break
                gen_ids.append(nxt)
                if tok.decode([nxt], skip_special_tokens=True).strip():
                    seen_non_ws = True
                o = model(
                    input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
                    cache=cache,
                    cache_position=torch.tensor([cur_pos], dtype=torch.long, device=device),
                    use_cache=True,
                    logits_to_keep=1,
                    return_dict=True,
                )
                cur_pos += 1
                nxt = int(torch.argmax(o.logits[0, -1], dim=-1).item())
            torch.cuda.synchronize(device)
            gen_ms_list.append((time.time() - t_g0) * 1000.0 + read_ms_list[-1])
            draft_line = tok.decode(gen_ids, skip_special_tokens=True).strip()
            t1g, mg, h3g = _rank_candidates_bm25(last2 + " " + draft_line, it["context"], it["gold_idx"])
            m_gen_draft["top1"].append(t1g); m_gen_draft["mrr"].append(mg); m_gen_draft["hit3"].append(h3g)

        def _agg(d: Dict[str, List[float]]) -> Dict[str, float]:
            return {
                "top1_pct": round(100.0 * float(np.mean(d["top1"])), 2),
                "mrr": round(float(np.mean(d["mrr"])), 4),
                "hit3_pct": round(100.0 * float(np.mean(d["hit3"])), 2),
            }

        entry: Dict[str, Any] = {
            "n_eval": len(m_attn_only["top1"]),
            "attn_idents_only": _agg(m_attn_only),
            "attn_idents_plus_last2": _agg(m_attn_plus_last2),
            "gen_draft_plus_last2": _agg(m_gen_draft),
            "mean_read_ms": round(float(np.mean(read_ms_list)), 2),
            "mean_gen_ms": round(float(np.mean(gen_ms_list)), 2),
            "elapsed_s": round(time.time() - ts, 1),
        }
        if model_tag == "qwen35_4b":
            entry["attn_4b_wiki_weights_plus_last2"] = _agg(m_attn_4b_plus)
        by_size[model_tag] = entry
        print(
            f"  [E2 {model_tag}] ({time.time()-ts:.1f}s) | "
            f"attn+last2={entry['attn_idents_plus_last2']['top1_pct']:.2f}% ({entry['mean_read_ms']:.1f}ms) | "
            f"gen+last2={entry['gen_draft_plus_last2']['top1_pct']:.2f}% ({entry['mean_gen_ms']:.1f}ms) | "
            f"attn_only={entry['attn_idents_only']['top1_pct']:.2f}%",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    res = {
        "experiment": "E2_CrossFile_Code_Retrieval_RepoBenchR_Python",
        "n_items": len(items),
        "baselines": {
            "last5_bm25": {
                "top1_pct": round(100.0 * float(np.mean(bm25_last5["top1"])), 2),
                "mrr": round(float(np.mean(bm25_last5["mrr"])), 4),
                "hit3_pct": round(100.0 * float(np.mean(bm25_last5["hit3"])), 2),
            },
            "last5_plus_imports_bm25": {
                "top1_pct": round(100.0 * float(np.mean(bm25_last5_imp["top1"])), 2),
                "mrr": round(float(np.mean(bm25_last5_imp["mrr"])), 4),
                "hit3_pct": round(100.0 * float(np.mean(bm25_last5_imp["hit3"])), 2),
            },
        },
        "by_size": by_size,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (RESULTS_P2 / "exp_e2_repobench_retrieval.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["c2", "e3", "f5", "e2"], choices=["c2", "e3", "f5", "e2"])
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    ensure_dirs()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for t in args.tasks:
        print(f"\n{'='*72}\nSTARTING TASK {t.upper()}\n{'='*72}", flush=True)
        if t == "c2":
            run_c2_spec_vs_draft(device)
        elif t == "e3":
            run_e3_trajectory_pointer(device)
        elif t == "f5":
            run_f5_write_gate(device)
        elif t == "e2":
            run_e2_repobench_retrieval(device)


if __name__ == "__main__":
    main()
