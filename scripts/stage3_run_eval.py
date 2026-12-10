#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from scry.data.bm25 import FastSparseBM25
from scry.data.open_corpus import DenseBGEM3Index, get_data_cache_dir
from scry.data.pools import load_musique_pools
from scry.data.stage2_code import load_musique_dev_d50
from scry.data.stage3_unseal import (
    STAGE3_LOCKED_CKPT_REL,
    build_reserve_half2_controlled_sufficiency_pools,
    build_reserve_half2_unrooted_d20_pools,
    unseal_stage3_reserve_half2,
    verify_stage3_lock,
)
from scry.eval.baselines import (
    BGEM3PoolPredictor,
    BGERerankerV2M3Predictor,
    JinaRerankerV3Predictor,
)
from scry.eval.harness import benchmark_solo_latency
from scry.eval.metrics import summarize_latency_ms
from scry.eval.stage2_eval import (
    STAGE2_ANSWERER_REGISTRY,
    _write_json,
    get_router_thresholds,
    load_stage2_frozen_answerer,
    load_stage2_router_checkpoint,
)
from scry.eval.stage3_eval import (
    evaluate_controlled_sufficiency_sealed,
    evaluate_frozen_4b_wave3_adasparse_sealed,
    evaluate_jina_2round_naive_prf_sealed,
    evaluate_order_invariance_sealed,
    evaluate_regime_b_sealed,
    evaluate_sealed_answerer_on_routed,
    evaluate_sealed_answerer_raw,
)
from scry.sdk.router import ScryRouter

ALL_STAGE3_ROUTE_ARMS = [
    "scry_omni_bf16_bs1",
    "scry_omni_bf16_bidir",
    "scry_omni_int4_bs1",
    "scry_omni_int4_bidir",
    "frozen_4b_wave3_adasparse",
    "jina_reranker_v3",
    "jina_reranker_v3_2round_prf",
    "bge_reranker_v2_m3",
    "pairwise_ce_omni",
    "qrepeat_seed42_bs1",
    "qrepeat_seed43_bs1",
    "qrepeat_seed44_bs1",
]


def _read_gpu_power_limit_w(device_str: str) -> Optional[float]:
    try:
        idx = int(device_str.split(":")[-1]) if ":" in device_str else 0
        out = subprocess.check_output(
            ["nvidia-smi", f"--id={idx}", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return float(out.splitlines()[0].strip())
    except Exception:
        return None


def _build_stage3_router(
    arm: str,
    device: str,
    ckpt_dir: Path,
    int4_dir: Path,
    pairwise_omni_ckpt: Path,
) -> Any:
    if arm == "scry_omni_bf16_bs1":
        r = ScryRouter.from_pretrained(ckpt_dir, quantization="none", mode="fast", device=device)
        r.name = arm
        return r
    if arm == "scry_omni_bf16_bidir":
        r = ScryRouter.from_pretrained(ckpt_dir, quantization="none", mode="order_invariant", device=device)
        r.name = arm
        return r
    if arm == "scry_omni_int4_bs1":
        r = ScryRouter.from_pretrained(int4_dir, quantization="int4", mode="fast", device=device)
        r.name = arm
        return r
    if arm == "scry_omni_int4_bidir":
        r = ScryRouter.from_pretrained(int4_dir, quantization="int4", mode="order_invariant", device=device)
        r.name = arm
        return r
    if arm == "jina_reranker_v3":
        return JinaRerankerV3Predictor(device=device, compile_model=False)
    if arm == "bge_reranker_v2_m3":
        return BGERerankerV2M3Predictor(device=device, batch_size=20, compile_model=False)
    if arm == "pairwise_ce_omni":
        m = load_stage2_router_checkpoint("pairwise_ce_0_8b", pairwise_omni_ckpt, device=device, min_query_tokens=512)
        m.name = arm
        return m
    if arm in ("qrepeat_seed42_bs1", "qrepeat_seed43_bs1", "qrepeat_seed44_bs1"):
        seed = arm.split("_")[1]
        p = Path(f"results/stage1/scry_0.8b_qrepeat_{seed}/final")
        m = load_stage2_router_checkpoint("scry_0_8b_bs1", p, device=device, min_query_tokens=256, compiled=False, bidir_ensemble=False)
        m.name = arm
        return m
    raise ValueError(f"Unsupported Stage-3 router arm: {arm}")


def _run_route_task(args: argparse.Namespace, bank_pkg: Dict[str, Any], s3_cache: Path) -> None:
    bm25 = FastSparseBM25(bank_pkg["bank_passages"], verbose=False)
    for ret in args.retrievers:
        fs_rec = json.loads((s3_cache / f"reserve_half2_{ret}_top50.json").read_text(encoding="utf-8"))
        top50 = fs_rec["top50_ids"][: args.limit] if args.limit else fs_rec["top50_ids"]
        dense_idx = None
        bge_enc = None
        if ret == "bge_m3":
            dense_idx = DenseBGEM3Index(s3_cache / "reserve_half2_bank_bge_m3_fp16.npy", device=args.device)
            bge_enc = BGEM3PoolPredictor(device=args.device)

        for arm in args.arms:
            if arm in ("frozen_4b_wave3_adasparse", "jina_reranker_v3_2round_prf", "qrepeat_seed42_bs1", "qrepeat_seed43_bs1", "qrepeat_seed44_bs1") and ret != "bm25":
                continue
            out_p = args.out_dir / "routed" / f"routed_s3_{ret}_{arm}.json"
            if out_p.exists() and not args.force:
                print(f"[SKIP] {out_p.name} already exists.", flush=True)
                continue

            if arm == "frozen_4b_wave3_adasparse":
                evaluate_frozen_4b_wave3_adasparse_sealed(
                    bank_pkg=bank_pkg, bm25=bm25, first_stage_top50=top50, device=args.device, save_path=out_p, limit=args.limit
                )
                continue
            if arm == "jina_reranker_v3_2round_prf":
                jina = JinaRerankerV3Predictor(device=args.device, compile_model=False)
                evaluate_jina_2round_naive_prf_sealed(
                    jina_predictor=jina, bank_pkg=bank_pkg, first_stage_top50=top50, bm25=bm25, save_path=out_p, limit=args.limit
                )
                del jina
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue

            router = _build_stage3_router(arm, args.device, args.ckpt_dir, args.int4_dir, args.pairwise_omni_ckpt)
            r_tau_sel, r_tau_stop = get_router_thresholds(router)
            evaluate_regime_b_sealed(
                predictor=router,
                bank_pkg=bank_pkg,
                first_stage_top50=top50,
                retriever_name=ret,
                bm25=bm25,
                dense_index=dense_idx,
                bge_encoder=bge_enc,
                save_path=out_p,
                tau_sel=r_tau_sel,
                tau_stop=r_tau_stop,
                limit=args.limit,
                arm_name_override=arm,
            )
            del router
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if bge_enc is not None:
            del bge_enc
        if dense_idx is not None:
            del dense_idx
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_answer_task(args: argparse.Namespace, bank_pkg: Dict[str, Any], s3_cache: Path) -> None:
    if not args.answerer:
        raise ValueError("--answerer is required for --task answer")
    device = torch.device(args.device)
    model, tok, _ = load_stage2_frozen_answerer(args.answerer, device=device)
    loaded_mt = (model, tok)
    bp = bank_pkg["bank_passages"]
    short_bs = max(1, int(args.batch_size))

    for ret in args.retrievers:
        fs_rec = json.loads((s3_cache / f"reserve_half2_{ret}_top50.json").read_text(encoding="utf-8"))
        top50 = fs_rec["top50_ids"][: args.limit] if args.limit else fs_rec["top50_ids"]
        meta = bank_pkg["meta"][: len(top50)]
        iids = [str(m["item_id"]) for m in meta]
        qs = [str(m["question"]) for m in meta]
        als = [list(m.get("aliases") or [m["answer"]]) for m in meta]
        ds_name = f"reserve_half2_{ret}"

        stuff10_ref: Optional[Dict[str, float]] = None
        stuff_refs: Dict[str, Dict[str, float]] = {}
        p_or = args.out_dir / "answerer" / f"s3_{args.answerer}_{ret}_oracle.json"
        if not p_or.exists() or args.force:
            ps_or = [[bp[int(m["gold_bank_pair"][0])], bp[int(m["gold_bank_pair"][1])]] for m in meta]
            evaluate_sealed_answerer_raw(
                args.answerer, iids, qs, als, ps_or, [1] * len(meta), "oracle", ds_name, device,
                save_path=p_or, batch_size=short_bs, loaded_model_tok=loaded_mt,
            )

        for k_st in (10, 20):
            p_st = args.out_dir / "answerer" / f"s3_{args.answerer}_{ret}_stuff_top{k_st}.json"
            if p_st.exists() and not args.force:
                rec_st = json.loads(p_st.read_text(encoding="utf-8"))
            else:
                bs_eff = min(short_bs, 16) if k_st <= 10 else min(short_bs, 4)
                ps_l = [[bp[int(pid)] for pid in row[:k_st]] for row in top50]
                ch_l = [
                    int(int(m["gold_bank_pair"][0]) in set(row[:k_st]) and int(m["gold_bank_pair"][1]) in set(row[:k_st]))
                    for m, row in zip(meta, top50)
                ]
                rec_st = evaluate_sealed_answerer_raw(
                    args.answerer, iids, qs, als, ps_l, ch_l, f"stuff_top{k_st}", ds_name, device,
                    save_path=p_st, batch_size=bs_eff, loaded_model_tok=loaded_mt,
                )
            ref_e = {
                "mean_n_selected": float(rec_st["summary"].get("mean_n_selected", float(k_st))),
                "mean_prompt_toks": float(rec_st["summary"]["mean_prompt_toks"]),
                "mean_net_passage_toks": float(rec_st["summary"].get("mean_net_passage_toks", 0.0)),
            }
            stuff_refs[f"stuff_top{k_st}"] = ref_e
            if k_st == 10:
                stuff10_ref = ref_e

        routed_dir = args.out_dir / "routed"
        for arm in args.arms:
            rp = routed_dir / f"routed_s3_{ret}_{arm}.json"
            if not rp.exists():
                continue
            routed_rec = json.loads(rp.read_text(encoding="utf-8"))
            is_omni_scry = arm.startswith("scry_omni_")
            op_points = (
                [("always_escalate", "t2"), ("id_tau_stop", "final"), ("bayes_prior_pi025", "bayes")]
                if is_omni_scry
                else ([("always_escalate", "t2")] if arm.startswith("qrepeat_") else [("final", "final")])
            )
            for op_suffix, op_kind in op_points:
                full_arm = f"{arm}_{op_suffix}" if (is_omni_scry or arm.startswith("qrepeat_")) else arm
                out_p = args.out_dir / "answerer" / f"s3_{args.answerer}_{ret}_{full_arm}.json"
                if out_p.exists() and not args.force:
                    continue
                evaluate_sealed_answerer_on_routed(
                    answerer_tag=args.answerer,
                    bank_pkg=bank_pkg,
                    routed_payload=routed_rec,
                    op_kind=op_kind,
                    full_arm_name=full_arm,
                    retriever_name=ret,
                    device=device,
                    save_path=out_p,
                    batch_size=short_bs,
                    stuffing_ref=stuff10_ref,
                    stuffing_refs=stuff_refs,
                    loaded_model_tok=loaded_mt,
                )

    del model, loaded_mt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _run_order_suff_task(args: argparse.Namespace, bank_pkg: Dict[str, Any]) -> None:
    receipt_p = args.out_dir / "stage3_unseal_receipt.json"
    d20_items = build_reserve_half2_unrooted_d20_pools(
        ckpt_dir=args.ckpt_dir, bank_pkg=bank_pkg, seed=42, target_k=20, receipt_path=receipt_p
    )
    suff_items = build_reserve_half2_controlled_sufficiency_pools(d20_items, seed=12345, target_k=20)
    if args.limit:
        d20_items = d20_items[: args.limit]
        suff_items = suff_items[: args.limit]

    for arm in args.arms:
        if not arm.startswith("scry_omni_"):
            continue
        router = _build_stage3_router(arm, args.device, args.ckpt_dir, args.int4_dir, args.pairwise_omni_ckpt)
        p_ord = args.out_dir / "diagnostics" / f"order_invariance_s3_{arm}.json"
        if not p_ord.exists() or args.force:
            evaluate_order_invariance_sealed(router, d20_items, n_shuffles=3, save_path=p_ord, arm_name_override=arm)
        p_suf = args.out_dir / "diagnostics" / f"sufficiency_s3_{arm}.json"
        if not p_suf.exists() or args.force:
            evaluate_controlled_sufficiency_sealed(router, suff_items, save_path=p_suf, arm_name_override=arm)
        del router
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _run_latency_task(args: argparse.Namespace, bank_pkg: Dict[str, Any]) -> None:
    pw = _read_gpu_power_limit_w(args.device)
    if pw is not None and pw < 599.0 and not args.allow_low_power:
        raise RuntimeError(f"GPU power limit is {pw} W (< 600 W)! Restore 600W before running Stage-3 solo latency.")

    device = torch.device(args.device)
    n_need = max(args.latency_warmup + args.latency_n_bench, 150)
    ds_pools = {
        "d20": load_musique_pools(split="validation", seed=42, target_k=20)[:n_need],
        "d50": load_musique_dev_d50(seed=42, target_k=50)[:n_need],
    }

    out_p = args.out_dir / "latency_stage3_bf16_vs_int4.json"
    results: Dict[str, Any] = {}
    if out_p.exists() and not args.force:
        results = dict(json.loads(out_p.read_text(encoding="utf-8")).get("arms") or {})

    bm25 = FastSparseBM25(bank_pkg["bank_passages"], verbose=False)
    bm_lats: List[float] = []
    for m in bank_pkg["meta"][: args.latency_n_bench]:
        t0 = time.perf_counter()
        _ = bm25.search_text_topk(f"{m['question']} {m['bridge_answer']}", k=20)
        bm_lats.append(1000.0 * (time.perf_counter() - t0))
    results["local_bm25_turn2_398k"] = {
        "status": "ok",
        "arm": "local_bm25_turn2_398k",
        "pool_depth": "398k_bank",
        "runtime": "cpu_ram",
        "summary": summarize_latency_ms(bm_lats),
        "raw_ms": [round(x, 4) for x in bm_lats],
    }

    lat_arms = [a for a in args.arms if a in ("scry_omni_bf16_bs1", "scry_omni_bf16_bidir", "scry_omni_int4_bs1", "scry_omni_int4_bidir")]
    if not lat_arms:
        lat_arms = ["scry_omni_bf16_bs1", "scry_omni_bf16_bidir", "scry_omni_int4_bs1", "scry_omni_int4_bidir"]

    for arm in lat_arms:
        router = _build_stage3_router(arm, args.device, args.ckpt_dir, args.int4_dir, args.pairwise_omni_ckpt)
        for d_tag, items in ds_pools.items():
            key = f"{arm}_{d_tag}_eager"
            print(f"[STAGE 3 SOLO LATENCY 600W] {key}", flush=True)

            def _step(it: Dict[str, Any]) -> Any:
                return router.predict_pool(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]])

            res = benchmark_solo_latency(_step, items, warmup=args.latency_warmup, n_bench=args.latency_n_bench, device=device)
            res["status"] = "ok"
            res["arm"] = arm
            res["pool_depth"] = d_tag
            res["runtime"] = "eager_int4" if "int4" in arm else "eager_bf16"
            results[key] = res
            s = res["summary"]
            print(f"  -> {key}: med={s['med_ms']:.2f} ms | mean={s['mean_ms']:.2f} ms | p90={s['p90_ms']:.2f} ms", flush=True)
        del router
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    _write_json(
        out_p,
        {
            "benchmark": "stage3_solo_latency_bf16_vs_int4_600w",
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
            "power_limit_watts": pw,
            "arms": results,
        },
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3: Sealed reserve_half2 (N=2,643) evaluation runner")
    ap.add_argument("--task", choices=["route", "answer", "order_suff", "latency"], required=True)
    ap.add_argument("--ckpt-dir", type=Path, default=STAGE3_LOCKED_CKPT_REL)
    ap.add_argument("--int4-dir", type=Path, default=Path("results/stage3/sdk/scry_0.8b_omni_int4"))
    ap.add_argument("--pairwise-omni-ckpt", type=Path, default=Path("results/stage2/pairwise_ce_0.8b_omni_seed42/final"))
    ap.add_argument("--retrievers", nargs="+", choices=["bm25", "bge_m3"], default=["bm25", "bge_m3"])
    ap.add_argument("--arms", nargs="+", choices=ALL_STAGE3_ROUTE_ARMS, default=ALL_STAGE3_ROUTE_ARMS)
    ap.add_argument("--answerer", choices=list(STAGE2_ANSWERER_REGISTRY.keys()), default=None)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out-dir", type=Path, default=Path("results/stage3"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--latency-warmup", type=int, default=10)
    ap.add_argument("--latency-n-bench", type=int, default=100)
    ap.add_argument("--allow-low-power", action="store_true", default=False)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipt_p = args.out_dir / "stage3_unseal_receipt.json"
    verify_stage3_lock(ckpt_dir=args.ckpt_dir, receipt_path=receipt_p)
    bank_pkg = unseal_stage3_reserve_half2(ckpt_dir=args.ckpt_dir, receipt_path=receipt_p)
    s3_cache = get_data_cache_dir("stage3_sealed")

    if args.task == "route":
        _run_route_task(args, bank_pkg, s3_cache)
    elif args.task == "answer":
        _run_answer_task(args, bank_pkg, s3_cache)
    elif args.task == "order_suff":
        _run_order_suff_task(args, bank_pkg)
    elif args.task == "latency":
        _run_latency_task(args, bank_pkg)


if __name__ == "__main__":
    main()
