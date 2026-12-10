#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from scry.data.bm25 import score_pool_bm25
from scry.data.code_locks import assert_pool_stage2_locks
from scry.data.stage2_code import load_musique_dev_d50
from scry.eval.answerer import (
    batched_greedy_decode,
    build_qa_prompt,
    clear_prompt_memo,
)
from scry.eval.metrics import (
    select_dynamic_indices,
    select_topk_indices,
    summarize_latency_ms,
)
from scry.eval.stage2_eval import (
    STAGE2_ANSWERER_REGISTRY,
    _write_json,
    get_router_thresholds,
    load_stage2_frozen_answerer,
    load_stage2_router_checkpoint,
)


def _sync_all_cuda() -> None:
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def _query_all_gpu_power_limits_w() -> List[float]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.limit", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        return [float(ln.strip()) for ln in out.splitlines() if ln.strip()]
    except Exception:
        return []


def _get_answerer_input_device(model: Any, fallback: torch.device) -> torch.device:
    try:
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        if emb is not None and hasattr(emb, "weight") and emb.weight.device.type != "meta":
            return emb.weight.device
        p0 = next(model.parameters()).device
        if p0.type != "meta":
            return p0
    except Exception:
        pass
    return fallback


def _bench_router_solo_d50(
    router_tag: str,
    ckpt_path: Path,
    items: Sequence[Dict[str, Any]],
    warmup: int,
    n_bench: int,
    device_str: str,
) -> Dict[str, Any]:
    router = load_stage2_router_checkpoint(
        "scry_0_8b_bs1",
        ckpt_path,
        device=device_str,
        min_query_tokens=512,
        compiled=False,
        bidir_ensemble=False,
    )
    tau_sel, _ = get_router_thresholds(router)

    def _run_one(it: Dict[str, Any]) -> Tuple[List[int], float]:
        cands = [str(c["formatted"]) for c in it["candidates"]]
        _sync_all_cuda()
        t0 = time.perf_counter()
        out = router.predict_pool(str(it["question"]), cands)
        _sync_all_cuda()
        ms = 1000.0 * (time.perf_counter() - t0)
        sel = out.get("selected_dynamic")
        if sel is None or not (2 <= len(sel) <= 4):
            sc = [float(x) for x in out["scores"]]
            pr = [float(x) for x in out["probs"]] if out.get("probs") is not None else None
            sel = select_dynamic_indices(sc, probs=pr, tau_sel=tau_sel, min_k=2, max_k=4)
        return [int(i) for i in sel], float(ms)

    warmup_sels: List[List[int]] = []
    for it in items[:warmup]:
        sel, _ = _run_one(it)
        warmup_sels.append(sel)

    bench_sels: List[List[int]] = []
    bench_ms: List[float] = []
    for it in items[warmup : warmup + n_bench]:
        sel, ms = _run_one(it)
        bench_sels.append(sel)
        bench_ms.append(round(ms, 4))

    del router
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "router_tag": router_tag,
        "checkpoint": str(ckpt_path),
        "tau_sel": float(tau_sel),
        "warmup": int(warmup),
        "n_bench": int(n_bench),
        "summary_router_ms": summarize_latency_ms(bench_ms),
        "warmup_selected": warmup_sels,
        "per_item_selected": bench_sels,
        "per_item_router_ms": bench_ms,
    }


def _bench_answerer_bs1_on_selections(
    model: Any,
    tok: Any,
    model_id: str,
    eval_dev: torch.device,
    items: Sequence[Dict[str, Any]],
    warmup_sels: Sequence[Sequence[int]],
    bench_sels: Sequence[Sequence[int]],
    bench_router_ms: Optional[Sequence[float]],
    max_prompt_len: int = 16384,
) -> Dict[str, Any]:
    warmup = len(warmup_sels)
    n_bench = len(bench_sels)

    def _run_one_ans(it: Dict[str, Any], sel: Sequence[int]) -> Tuple[float, int, int]:
        ps = [str(it["candidates"][int(i)]["formatted"]) for i in sel]
        prompt = build_qa_prompt(str(it["question"]), ps)
        clear_prompt_memo()
        _sync_all_cuda()
        t0 = time.perf_counter()
        _, ptoks, gtoks = batched_greedy_decode(
            model=model,
            tok=tok,
            prompts=[prompt],
            model_id=model_id,
            device=eval_dev,
            batch_size=1,
            max_new_tokens=20,
            max_prompt_len=max_prompt_len,
        )
        _sync_all_cuda()
        ms = 1000.0 * (time.perf_counter() - t0)
        return float(ms), int(ptoks[0]), int(gtoks[0])

    for it, sel in zip(items[:warmup], warmup_sels):
        _run_one_ans(it, sel)

    ans_ms_list: List[float] = []
    e2e_ms_list: List[float] = []
    ptok_list: List[int] = []
    gtok_list: List[int] = []
    nsel_list: List[int] = []
    r_list = list(bench_router_ms) if bench_router_ms is not None else [0.0] * n_bench

    for idx, (it, sel) in enumerate(zip(items[warmup : warmup + n_bench], bench_sels)):
        a_ms, pt, gt = _run_one_ans(it, sel)
        r_ms = float(r_list[idx])
        ans_ms_list.append(round(a_ms, 4))
        e2e_ms_list.append(round(r_ms + a_ms, 4))
        ptok_list.append(pt)
        gtok_list.append(gt)
        nsel_list.append(len(sel))

    return {
        "n_bench": int(n_bench),
        "mean_n_selected": round(float(np.mean(nsel_list)), 3) if nsel_list else 0.0,
        "mean_prompt_toks": round(float(np.mean(ptok_list)), 1) if ptok_list else 0.0,
        "mean_gen_toks": round(float(np.mean(gtok_list)), 2) if gtok_list else 0.0,
        "router_ms": summarize_latency_ms(r_list) if bench_router_ms is not None else {"med_ms": 0.0, "mean_ms": 0.0, "p90_ms": 0.0, "p95_ms": 0.0},
        "answerer_ms": summarize_latency_ms(ans_ms_list),
        "e2e_ms": summarize_latency_ms(e2e_ms_list),
        "raw_router_ms": [round(float(x), 4) for x in r_list],
        "raw_answerer_ms": ans_ms_list,
        "raw_e2e_ms": e2e_ms_list,
        "raw_prompt_toks": ptok_list,
        "raw_gen_toks": gtok_list,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Task 2: Matched bs=1 vs bs=1 d=50 E2E latency benchmark (600.00 W)")
    ap.add_argument(
        "--answerers",
        nargs="+",
        choices=list(STAGE2_ANSWERER_REGISTRY.keys()),
        default=["qwen35_4b", "qwen35_9b", "llama31_8b", "mistral_7b"],
    )
    ap.add_argument("--qrepeat-ckpt", type=Path, default=Path("results/stage1/scry_0.8b_qrepeat_seed42/final"))
    ap.add_argument("--omni-ckpt", type=Path, default=Path("results/stage2/scry_0.8b_omni_seed42/final"))
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--device-map", type=str, default=None, help="Set 'auto' for Qwen4-35B-A3B across 2 GPUs")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--n-bench", type=int, default=100)
    ap.add_argument("--out-json", type=Path, default=Path("results/stage2/latency_d50_bs1_e2e.json"))
    ap.add_argument("--allow-low-power", action="store_true", default=False)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    power_limits = _query_all_gpu_power_limits_w()
    if power_limits and any(p < 599.0 for p in power_limits) and not args.allow_low_power:
        raise RuntimeError(
            f"GPU power limit is {power_limits} W (< 600.00 W)! Restore 600.00 W before running Task 2 solo E2E latency."
        )

    n_total = int(args.warmup) + int(args.n_bench)
    items = load_musique_dev_d50(seed=42, target_k=50)[:n_total]
    assert_pool_stage2_locks(items, context="stage2_bench_d50_bs1_e2e")
    item_ids_bench = [str(it["item_id"]) for it in items[args.warmup : n_total]]

    stuff50_orders = [
        select_topk_indices(score_pool_bm25(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]]), k=50)
        for it in items
    ]

    payload: Dict[str, Any] = {}
    if args.out_json.exists():
        try:
            payload = json.loads(args.out_json.read_text(encoding="utf-8"))
        except Exception:
            payload = {}

    payload.setdefault("benchmark", "stage2_d50_matched_bs1_e2e_600w")
    payload["dataset"] = "musique_dev_d50"
    payload["warmup"] = int(args.warmup)
    payload["n_bench"] = int(args.n_bench)
    payload["item_ids_bench"] = item_ids_bench
    payload["power_limits_watts"] = power_limits
    payload["gpu_name"] = torch.cuda.get_device_name(torch.device(args.device)) if torch.cuda.is_available() else "cpu"
    router_solo: Dict[str, Any] = dict(payload.get("router_solo_d50") or {})
    answerer_results: Dict[str, Any] = dict(payload.get("answerers") or {})

    for r_tag, ckpt_p in (("scry_qrepeat_bs1", args.qrepeat_ckpt), ("scry_omni_bs1", args.omni_ckpt)):
        if r_tag not in router_solo or args.force or len(router_solo[r_tag].get("per_item_router_ms", [])) != args.n_bench:
            print(f"[Task 2 Solo Router 600W] {r_tag} ({ckpt_p})...", flush=True)
            router_solo[r_tag] = _bench_router_solo_d50(
                r_tag, ckpt_p, items, warmup=args.warmup, n_bench=args.n_bench, device_str=args.device
            )
            sm = router_solo[r_tag]["summary_router_ms"]
            print(f"  -> {r_tag}: med={sm['med_ms']:.2f} ms | mean={sm['mean_ms']:.2f} ms | p90={sm['p90_ms']:.2f} ms", flush=True)
            payload["router_solo_d50"] = router_solo
            payload["answerers"] = answerer_results
            _write_json(args.out_json, payload)

    dev = torch.device(args.device)
    for ans_tag in args.answerers:
        if ans_tag in answerer_results and not args.force:
            print(f"[SKIP] {ans_tag} already benchmarked in {args.out_json.name}", flush=True)
            continue

        eff_dm = args.device_map if args.device_map is not None else ("auto" if ans_tag == "qwen4_35b_a3b" else None)
        print(f"[Task 2 bs=1 E2E 600W] Loading frozen {ans_tag} (device_map={eff_dm})...", flush=True)
        model, tok, model_id = load_stage2_frozen_answerer(ans_tag, device=dev, device_map=eff_dm)
        eval_dev = _get_answerer_input_device(model, dev)

        arms_out: Dict[str, Any] = {}
        print(f"  [{ans_tag}] stuff_top50 (bs=1, warmup={args.warmup}, n={args.n_bench})...", flush=True)
        arms_out["stuff_top50"] = _bench_answerer_bs1_on_selections(
            model, tok, model_id, eval_dev, items,
            warmup_sels=stuff50_orders[: args.warmup],
            bench_sels=stuff50_orders[args.warmup : n_total],
            bench_router_ms=None,
            max_prompt_len=16384,
        )
        st_med = arms_out["stuff_top50"]["e2e_ms"]["med_ms"]
        st_mean = arms_out["stuff_top50"]["e2e_ms"]["mean_ms"]
        print(f"    -> stuff_top50: e2e med={st_med:.2f} ms | mean={st_mean:.2f} ms | toks={arms_out['stuff_top50']['mean_prompt_toks']}", flush=True)

        for r_tag in ("scry_qrepeat_bs1", "scry_omni_bs1"):
            r_rec = router_solo[r_tag]
            print(f"  [{ans_tag}] {r_tag} (bs=1, warmup={args.warmup}, n={args.n_bench})...", flush=True)
            res = _bench_answerer_bs1_on_selections(
                model, tok, model_id, eval_dev, items,
                warmup_sels=r_rec["warmup_selected"],
                bench_sels=r_rec["per_item_selected"],
                bench_router_ms=r_rec["per_item_router_ms"],
                max_prompt_len=16384,
            )
            e_med = res["e2e_ms"]["med_ms"]
            e_mean = res["e2e_ms"]["mean_ms"]
            res["speedup_vs_stuff_top50_med_x"] = round(st_med / e_med, 3) if e_med > 0 else None
            res["speedup_vs_stuff_top50_mean_x"] = round(st_mean / e_mean, 3) if e_mean > 0 else None
            arms_out[r_tag] = res
            print(
                f"    -> {r_tag}: router={res['router_ms']['med_ms']:.2f} ms + ans={res['answerer_ms']['med_ms']:.2f} ms "
                f"= e2e med={e_med:.2f} ms ({res['speedup_vs_stuff_top50_med_x']:.2f}× vs stuff_top50)",
                flush=True,
            )

        answerer_results[ans_tag] = {
            "answerer_tag": ans_tag,
            "model_id": model_id,
            "device_map": eff_dm,
            "power_limits_watts": _query_all_gpu_power_limits_w(),
            "arms": arms_out,
        }
        payload["router_solo_d50"] = router_solo
        payload["answerers"] = answerer_results
        _write_json(args.out_json, payload)

        del model, tok
        clear_prompt_memo()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[Task 2 Complete] Saved -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
