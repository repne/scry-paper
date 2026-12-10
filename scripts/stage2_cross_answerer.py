#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from scry.data.bm25 import FastSparseBM25, score_pool_bm25
from scry.data.code_locks import assert_pool_stage2_locks, assert_stage2_locks
from scry.data.open_corpus import (
    DenseBGEM3Index,
    get_2wiki_dev_slice,
    get_data_cache_dir,
    load_2wiki_dev_open_corpus_bank,
)
from scry.data.pools import get_hotpotqa_train_titles, load_2wiki_dev_500_1500, load_musique_pools
from scry.data.stage2_code import load_musique_dev_d50
from scry.eval.baselines import (
    BGEM3PoolPredictor,
    BGERerankerV2M3Predictor,
    JinaRerankerV3Predictor,
)
from scry.eval.harness import (
    benchmark_solo_latency,
    evaluate_regime_a,
    evaluate_regime_b_open_corpus,
)
from scry.eval.metrics import select_topk_indices
from scry.eval.stage2_eval import (
    STAGE2_ANSWERER_REGISTRY,
    _write_json,
    evaluate_cross_answerer_on_pools,
    evaluate_cross_answerer_raw,
    get_router_thresholds,
    load_stage2_frozen_answerer,
    load_stage2_router_checkpoint,
)

ALL_TRACK2A_DATASETS = [
    "musique_dev_d20",
    "musique_dev_d50",
    "2wiki_dev",
    "regime_b_bm25",
    "regime_b_bge_m3",
]


def _load_regime_a_dataset(name: str, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    if name == "musique_dev_d20":
        items = load_musique_pools(split="validation", seed=42, target_k=20)
    elif name == "musique_dev_d50":
        items = load_musique_dev_d50(seed=42, target_k=50)
    elif name == "2wiki_dev":
        hp_titles = get_hotpotqa_train_titles(seed=42, n_items=20000)
        items = load_2wiki_dev_500_1500(seed=42, target_k=20, hotpot_train_titles=hp_titles)
    else:
        raise ValueError(f"Unsupported Regime A dataset: {name}")
    assert_pool_stage2_locks(items, context=f"stage2_cross_ans:{name}")
    return items[:limit] if limit else items


def _bayes_prior_escalated(
    p_suff: Optional[float],
    tau_stop: float = 0.5,
    pi_live: float = 0.25,
    pi_cal: float = 0.50,
) -> bool:
    if p_suff is None:
        return True
    p_c = min(max(float(p_suff), 1e-6), 1.0 - 1e-6)
    logit_cal = math.log(p_c / (1.0 - p_c))
    shift = math.log((pi_live / (1.0 - pi_live)) / (pi_cal / (1.0 - pi_cal)))
    p_bayes = 1.0 / (1.0 + math.exp(-(logit_cal + shift)))
    return bool(p_bayes < float(tau_stop))


def _resolve_answerer_batch_size(
    answerer_tag: str,
    requested_bs: int,
    is_stuffing: bool = False,
    k_st: int = 4,
) -> int:
    req = max(1, int(requested_bs))
    if answerer_tag == "qwen4_35b_a3b":
        capped = min(req, 8)
        if not is_stuffing:
            return capped
        if k_st <= 10:
            return min(capped, 4)
        return 1

    short_bs = 64 if req in (8, 16) else req
    if not is_stuffing:
        return short_bs
    if k_st <= 10:
        return min(short_bs, 16)
    return min(short_bs, 4)


def _run_d20_d50_solo_latency(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    ds_pools = {
        "d20": load_musique_pools(split="validation", seed=42, target_k=20)[: max(args.latency_warmup + args.latency_n_bench, 150)],
        "d50": load_musique_dev_d50(seed=42, target_k=50)[: max(args.latency_warmup + args.latency_n_bench, 150)],
    }

    arms_to_bench: List[tuple[str, Any]] = []
    if args.scry_ckpt:
        for mode in args.router_modes:
            arm_tag = "scry_0_8b_bidir" if mode == "bidir" else "scry_0_8b_bs1"
            arms_to_bench.append((arm_tag, ("scry", args.scry_ckpt, mode == "bidir")))
    if args.pairwise_ckpt:
        arms_to_bench.append(("pairwise_ce_0_8b", ("pairwise", args.pairwise_ckpt, False)))
    for ext in args.baseline_routers:
        arms_to_bench.append((ext, ("ext", ext, False)))

    out_p = args.out_dir.parent / "latency_stage2_d20_d50.json"
    results: Dict[str, Any] = {}
    if out_p.exists() and not args.force:
        try:
            results = dict(json.loads(out_p.read_text(encoding="utf-8")).get("arms") or {})
        except Exception:
            results = {}

    for arm_name, (kind, ref, is_bidir) in arms_to_bench:
        if kind == "scry":
            pred = load_stage2_router_checkpoint(
                arm_name, ref, device=args.device, min_query_tokens=512, compiled=args.compiled_router, bidir_ensemble=is_bidir
            )
        elif kind == "pairwise":
            pred = load_stage2_router_checkpoint("pairwise_ce_0_8b", ref, device=args.device, min_query_tokens=512)
        elif ref == "jina_reranker_v3":
            pred = JinaRerankerV3Predictor(device=args.device, compile_model=False)
        elif ref == "bge_reranker_v2_m3":
            pred = BGERerankerV2M3Predictor(device=args.device, batch_size=20, compile_model=False)
        else:
            continue

        for d_tag, items in ds_pools.items():
            key = f"{arm_name}_{d_tag}_eager"
            print(f"[STAGE 2 SOLO LATENCY] {key} (warmup={args.latency_warmup}, n={args.latency_n_bench})", flush=True)

            def _step(it: Dict[str, Any]) -> Any:
                return pred.predict_pool(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]])

            res = benchmark_solo_latency(_step, items, warmup=args.latency_warmup, n_bench=args.latency_n_bench, device=device)
            res["status"] = "ok"
            res["arm"] = arm_name
            res["pool_depth"] = d_tag
            res["runtime"] = "compiled" if args.compiled_router else "eager_bf16"
            results[key] = res
            s = res["summary"]
            print(f"  -> {key}: med={s['med_ms']:.2f} ms | mean={s['mean_ms']:.2f} ms | p90={s['p90_ms']:.2f} ms", flush=True)

        del pred
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _write_json(
            out_p,
            {
                "benchmark": "stage2_solo_latency_d20_d50_eager_bf16",
                "device": args.device,
                "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
                "arms": results,
            },
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 Track 2A: Cross-Answerer Transfer & Token Compression")
    ap.add_argument("--answerer", choices=list(STAGE2_ANSWERER_REGISTRY.keys()), default=None)
    ap.add_argument("--datasets", nargs="+", choices=ALL_TRACK2A_DATASETS, default=ALL_TRACK2A_DATASETS)
    ap.add_argument("--scry-ckpt", type=Path, default=None, help="Scry checkpoint (e.g. Stage-1 qrepeat seed42)")
    ap.add_argument("--pairwise-ckpt", type=Path, default=None, help="Matched Pairwise-CE checkpoint")
    ap.add_argument("--router-modes", nargs="+", choices=["bs1", "bidir"], default=["bs1", "bidir"])
    ap.add_argument("--baseline-routers", nargs="*", choices=["jina_reranker_v3", "bge_reranker_v2_m3"], default=["jina_reranker_v3", "bge_reranker_v2_m3"])
    ap.add_argument("--route-only", action="store_true", help="Only compute & save routed selection JSONs (no answerer)")
    ap.add_argument("--use-precomputed-only", action="store_true", help="Skip live routing; score saved `routed_*.json` (ideal for mosaix/.venv Qwen4-35B-A3B)")
    ap.add_argument("--include-stuffing", action="store_true", default=True)
    ap.add_argument("--compiled-router", action="store_true", default=False, help="Off by default (eager BF16 runtime)")
    ap.add_argument("--device-map", type=str, default=None, help="Optional HF device_map (e.g. 'auto' for 70GB Qwen4-35B-A3B)")
    ap.add_argument("--api-base", type=str, default=None, help="Optional OpenAI-compatible base URL")
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage2/cross_answerer"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--bench-d50-latency", action="store_true", help="Run strictly solo idle-GPU d=20 & d=50 eager BF16 latency benchmark")
    ap.add_argument("--latency-warmup", type=int, default=10)
    ap.add_argument("--latency-n-bench", type=int, default=100)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.bench_d50_latency:
        _run_d20_d50_solo_latency(args)
        if args.answerer is None and not args.route_only:
            return

    device = torch.device(args.device)
    oc_dir = get_data_cache_dir("open_corpus")
    need_bank = any(d.startswith("regime_b_") for d in args.datasets)
    bank_pkg = load_2wiki_dev_open_corpus_bank() if need_bank else None
    bm25 = FastSparseBM25(bank_pkg["bank_passages"], verbose=False) if (need_bank and not args.use_precomputed_only) else None

    routed_arms: List[str] = []
    if not args.use_precomputed_only:
        router_specs: List[tuple[str, Any]] = []
        if args.scry_ckpt:
            for mode in args.router_modes:
                tag = "scry_0_8b_bidir" if mode == "bidir" else "scry_0_8b_bs1"
                router_specs.append((tag, ("scry", args.scry_ckpt, mode == "bidir")))
        if args.pairwise_ckpt:
            router_specs.append(("pairwise_ce_0_8b", ("pairwise", args.pairwise_ckpt, False)))
        for ext in args.baseline_routers:
            router_specs.append((ext, ("ext", ext, False)))

        for arm_tag, (kind, ref, is_bidir) in router_specs:
            routed_arms.append(arm_tag)
            missing_ds = [ds for ds in args.datasets if not (args.out_dir / f"routed_{ds}_{arm_tag}.json").exists() or args.force]
            if not missing_ds:
                continue
            if kind == "scry":
                router = load_stage2_router_checkpoint(
                    arm_tag, ref, device=args.device, min_query_tokens=512, compiled=args.compiled_router, bidir_ensemble=is_bidir
                )
            elif kind == "pairwise":
                router = load_stage2_router_checkpoint("pairwise_ce_0_8b", ref, device=args.device, min_query_tokens=512)
            elif ref == "jina_reranker_v3":
                router = JinaRerankerV3Predictor(device=args.device, compile_model=False)
            elif ref == "bge_reranker_v2_m3":
                router = BGERerankerV2M3Predictor(device=args.device, batch_size=20, compile_model=False)
            else:
                continue

            r_tau_sel, r_tau_stop = get_router_thresholds(router)
            for ds in missing_ds:
                sel_p = args.out_dir / f"routed_{ds}_{arm_tag}.json"
                if ds in ("musique_dev_d20", "musique_dev_d50", "2wiki_dev"):
                    items = _load_regime_a_dataset(ds, limit=args.limit)
                    evaluate_regime_a(router, items, tau_sel=r_tau_sel, save_path=sel_p)
                else:
                    assert bank_pkg is not None and bm25 is not None
                    ret = "bm25" if ds == "regime_b_bm25" else "bge_m3"
                    fs_rec = json.loads((oc_dir / f"2wiki_500_1500_{ret}_top50.json").read_text(encoding="utf-8"))
                    top50 = fs_rec["top50_ids"][: args.limit] if args.limit else fs_rec["top50_ids"]
                    dense_idx = None
                    bge_enc = None
                    if ret == "bge_m3":
                        dense_idx = DenseBGEM3Index(oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy", device=args.device)
                        bge_enc = BGEM3PoolPredictor(device=args.device)
                    evaluate_regime_b_open_corpus(
                        predictor=router,
                        bank_pkg=bank_pkg,
                        first_stage_top50=top50,
                        retriever_name=ret,
                        bm25=bm25,
                        dense_index=dense_idx,
                        bge_encoder=bge_enc,
                        save_path=sel_p,
                        slice_start=500,
                        slice_end=500 + len(top50),
                        tau_sel=r_tau_sel,
                        tau_stop=r_tau_stop,
                    )
                    if bge_enc is not None:
                        del bge_enc
                    if dense_idx is not None:
                        del dense_idx
            del router
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if args.route_only or args.answerer is None:
        return

    if args.use_precomputed_only or not routed_arms:
        seen_a = set(routed_arms)
        for ds in args.datasets:
            pref = f"routed_{ds}_"
            for p in sorted(args.out_dir.glob(f"{pref}*.json")):
                a = p.stem[len(pref) :]
                if a not in seen_a:
                    seen_a.add(a)
                    routed_arms.append(a)

    loaded_mt = None
    if not args.api_base:
        print(f"[Track 2A Cross-Answerer] Loading frozen {args.answerer} ({STAGE2_ANSWERER_REGISTRY[args.answerer]})...", flush=True)
        model, tok, _ = load_stage2_frozen_answerer(args.answerer, device=device, device_map=args.device_map)
        loaded_mt = (model, tok)

    short_bs = _resolve_answerer_batch_size(args.answerer, args.batch_size, is_stuffing=False)
    for ds in args.datasets:
        if ds in ("musique_dev_d20", "musique_dev_d50", "2wiki_dev"):
            items = _load_regime_a_dataset(ds, limit=args.limit)
            pool_k = len(items[0]["candidates"]) if items else 20
            max_plen = 16384 if pool_k > 20 else 8192
            stuff_ref: Optional[Dict[str, float]] = None
            stuff_refs: Dict[str, Dict[str, float]] = {}

            if args.include_stuffing:
                p_or = args.out_dir / f"cross_{args.answerer}_{ds}_oracle.json"
                if not p_or.exists() or args.force:
                    sel_or = [list(it["gold_hop_order"]) or list(it["gold_indices"]) for it in items]
                    evaluate_cross_answerer_on_pools(
                        args.answerer, items, sel_or, "oracle", ds, device, save_path=p_or,
                        batch_size=short_bs, api_base=args.api_base, loaded_model_tok=loaded_mt,
                        max_prompt_len=max_plen,
                    )

                bm_orders = [
                    select_topk_indices(score_pool_bm25(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]]), k=pool_k)
                    for it in items
                ]
                for k_st in sorted({10, pool_k}):
                    p_st = args.out_dir / f"cross_{args.answerer}_{ds}_stuff_top{k_st}.json"
                    if p_st.exists() and not args.force:
                        rec_st = json.loads(p_st.read_text(encoding="utf-8"))
                    else:
                        bs_eff = _resolve_answerer_batch_size(args.answerer, args.batch_size, is_stuffing=True, k_st=k_st)
                        rec_st = evaluate_cross_answerer_on_pools(
                            args.answerer, items, [o[:k_st] for o in bm_orders], f"stuff_top{k_st}", ds, device,
                            save_path=p_st, batch_size=bs_eff, api_base=args.api_base, loaded_model_tok=loaded_mt,
                            max_prompt_len=max_plen,
                        )
                    ref_entry = {
                        "mean_n_selected": float(rec_st["summary"].get("mean_n_selected", k_st)),
                        "mean_prompt_toks": float(rec_st["summary"]["mean_prompt_toks"]),
                        "mean_net_passage_toks": float(rec_st["summary"].get("mean_net_passage_toks", 0.0)),
                    }
                    stuff_refs[f"stuff_top{k_st}"] = ref_entry
                    if k_st == pool_k:
                        stuff_ref = ref_entry

            for arm_tag in routed_arms:
                sel_p = args.out_dir / f"routed_{ds}_{arm_tag}.json"
                if not sel_p.exists():
                    continue
                rec = json.loads(sel_p.read_text(encoding="utf-8"))
                r_items = rec["items"][: len(items)]
                sel_use = [r.get("selected_dynamic") or r.get("selected_k4") for r in r_items]
                r_lats = [r.get("latency_ms") for r in r_items]
                p_out = args.out_dir / f"cross_{args.answerer}_{ds}_{arm_tag}.json"
                if not p_out.exists() or args.force:
                    evaluate_cross_answerer_on_pools(
                        args.answerer, items, sel_use, arm_tag, ds, device, save_path=p_out,
                        batch_size=short_bs, router_latencies_ms=r_lats, stuffing_ref=stuff_ref,
                        stuffing_refs=stuff_refs or None, api_base=args.api_base, loaded_model_tok=loaded_mt,
                        max_prompt_len=max_plen,
                    )
        else:
            assert bank_pkg is not None
            ret = "bm25" if ds == "regime_b_bm25" else "bge_m3"
            bp = bank_pkg["bank_passages"]
            fs_rec = json.loads((oc_dir / f"2wiki_500_1500_{ret}_top50.json").read_text(encoding="utf-8"))
            top50 = fs_rec["top50_ids"][: args.limit] if args.limit else fs_rec["top50_ids"]
            meta = get_2wiki_dev_slice(bank_pkg, start=500, end=500 + len(top50))
            iids = [str(m["item_id"]) for m in meta]
            qs = [str(m["question"]) for m in meta]
            als = [list(m.get("aliases") or [m["answer"]]) for m in meta]
            nhops = [2] * len(meta)
            assert_stage2_locks(iids, context=f"stage2_cross_ans:{ds}")

            stuff10_ref: Optional[Dict[str, float]] = None
            stuff_refs_b: Dict[str, Dict[str, float]] = {}
            if args.include_stuffing:
                p_or_b = args.out_dir / f"cross_{args.answerer}_{ds}_oracle.json"
                if not p_or_b.exists() or args.force:
                    ps_or = [[bp[int(m["gold_bank_pair"][0])], bp[int(m["gold_bank_pair"][1])]] for m in meta]
                    evaluate_cross_answerer_raw(
                        args.answerer, iids, qs, als, ps_or, [1] * len(meta), nhops, "oracle", ds, device,
                        save_path=p_or_b, batch_size=short_bs, api_base=args.api_base, loaded_model_tok=loaded_mt,
                    )
                for k_st in (10, 20):
                    p_st = args.out_dir / f"cross_{args.answerer}_{ds}_stuff_top{k_st}.json"
                    if p_st.exists() and not args.force:
                        rec_st = json.loads(p_st.read_text(encoding="utf-8"))
                    else:
                        bs_eff = _resolve_answerer_batch_size(args.answerer, args.batch_size, is_stuffing=True, k_st=k_st)
                        ps_l = [[bp[int(pid)] for pid in row[:k_st]] for row in top50]
                        ch_l = [
                            int(int(m["gold_bank_pair"][0]) in set(row[:k_st]) and int(m["gold_bank_pair"][1]) in set(row[:k_st]))
                            for m, row in zip(meta, top50)
                        ]
                        rec_st = evaluate_cross_answerer_raw(
                            args.answerer, iids, qs, als, ps_l, ch_l, nhops, f"stuff_top{k_st}", ds, device,
                            save_path=p_st, batch_size=bs_eff, api_base=args.api_base, loaded_model_tok=loaded_mt,
                        )
                    ref_entry = {
                        "mean_n_selected": float(rec_st["summary"].get("mean_n_selected", float(k_st))),
                        "mean_prompt_toks": float(rec_st["summary"]["mean_prompt_toks"]),
                        "mean_net_passage_toks": float(rec_st["summary"].get("mean_net_passage_toks", 0.0)),
                    }
                    stuff_refs_b[f"stuff_top{k_st}"] = ref_entry
                    if k_st == 10:
                        stuff10_ref = ref_entry

            for arm_tag in routed_arms:
                sel_p = args.out_dir / f"routed_{ds}_{arm_tag}.json"
                if not sel_p.exists():
                    continue
                rec = json.loads(sel_p.read_text(encoding="utf-8"))
                r_items = rec["items"][: len(meta)]
                tau_stop_id = float(rec.get("tau_stop") if rec.get("tau_stop") is not None else 0.5)
                is_scry = arm_tag.startswith("scry_")
                op_points = (
                    [("always_escalate", "t2"), ("id_tau_stop", "final"), ("bayes_prior_pi025", "bayes")]
                    if is_scry
                    else [("final", "final")]
                )
                for op_suffix, op_kind in op_points:
                    full_arm = f"{arm_tag}_{op_suffix}" if is_scry else arm_tag
                    p_out = args.out_dir / f"cross_{args.answerer}_{ds}_{full_arm}.json"
                    if p_out.exists() and not args.force:
                        continue
                    ps_l: List[List[str]] = []
                    ch_l: List[int] = []
                    r_lats: List[Optional[float]] = []
                    for m, r in zip(meta, r_items):
                        g1, g2 = int(m["gold_bank_pair"][0]), int(m["gold_bank_pair"][1])
                        t1_lat = float(r.get("turn1_latency_ms") or 0.0)
                        t2_lat = float(r.get("turn2_latency_ms") or 0.0)
                        if op_kind == "t2":
                            pids = r["turn2_selected_pids"]
                            r_lats.append(t1_lat + t2_lat)
                        elif op_kind == "bayes":
                            esc = _bayes_prior_escalated(
                                r.get("p_sufficient"), tau_stop=tau_stop_id, pi_live=0.25, pi_cal=0.50
                            )
                            pids = r["turn2_selected_pids"] if esc else r["turn1_selected_pids"]
                            r_lats.append(t1_lat + (t2_lat if esc else 0.0))
                        else:
                            pids = r["final_selected_pids"]
                            esc = bool(r.get("escalated_at_tau_stop", False))
                            r_lats.append(t1_lat + (t2_lat if esc else 0.0))
                        ps_l.append([bp[int(pid)] for pid in pids])
                        s_p = set(int(x) for x in pids)
                        ch_l.append(int(g1 in s_p and g2 in s_p))
                    evaluate_cross_answerer_raw(
                        args.answerer, iids, qs, als, ps_l, ch_l, nhops, full_arm, ds, device,
                        save_path=p_out, batch_size=short_bs, router_latencies_ms=r_lats,
                        stuffing_ref=stuff10_ref, stuffing_refs=stuff_refs_b or None,
                        api_base=args.api_base, loaded_model_tok=loaded_mt,
                    )

    if loaded_mt is not None:
        del loaded_mt
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
