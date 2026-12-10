#!/usr/bin/env python3

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import torch

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _p in (_SRC_DIR, _REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scry.data.pools import load_musique_pools
from scry.eval.baselines import (
    BGEM3PoolPredictor,
    BGERerankerV2M3Predictor,
    BM25PoolPredictor,
    DecodedListwisePredictor,
    Frozen4BPrefillPredictor,
    JinaRerankerV3Predictor,
)
from scry.eval.harness import benchmark_solo_latency

DEFAULT_BENCH_ARMS = [
    "bm25",
    "bge_m3_eager",
    "bge_reranker_v2_m3_bs20_eager",
    "bge_reranker_v2_m3_bs20_compiled",
    "jina_reranker_v3_eager",
    "jina_reranker_v3_compiled",
    "frozen_4b_b2_eager",
    "converged_4b_g2b_eager",
    "decoded_listwise_0.8b_eager",
    "decoded_listwise_0.8b_compiled",
    "decoded_listwise_4b_eager",
    "decoded_listwise_4b_compiled",
]


def _make_predictor(arm: str, device: str) -> Any:
    if arm == "bm25":
        return BM25PoolPredictor()
    if arm == "bge_m3_eager":
        return BGEM3PoolPredictor(device=device)
    if arm == "bge_reranker_v2_m3_bs20_eager":
        return BGERerankerV2M3Predictor(device=device, batch_size=20, compile_model=False)
    if arm == "bge_reranker_v2_m3_bs20_compiled":
        return BGERerankerV2M3Predictor(device=device, batch_size=20, compile_model=True)
    if arm == "jina_reranker_v3_eager":
        return JinaRerankerV3Predictor(device=device, compile_model=False)
    if arm == "jina_reranker_v3_compiled":
        return JinaRerankerV3Predictor(device=device, compile_model=True)
    if arm == "frozen_4b_b2_eager":
        return Frozen4BPrefillPredictor(device=device, mode="frozen_b2")
    if arm == "converged_4b_g2b_eager":
        return Frozen4BPrefillPredictor(device=device, mode="g2b_qk_lora")
    if arm == "decoded_listwise_0.8b_eager":
        return DecodedListwisePredictor(model_id="Qwen/Qwen3.5-0.8B", device=device, compile_decode=False)
    if arm == "decoded_listwise_0.8b_compiled":
        return DecodedListwisePredictor(model_id="Qwen/Qwen3.5-0.8B", device=device, compile_decode=True)
    if arm == "decoded_listwise_4b_eager":
        return DecodedListwisePredictor(model_id="Qwen/Qwen3.5-4B", device=device, compile_decode=False)
    if arm == "decoded_listwise_4b_compiled":
        return DecodedListwisePredictor(model_id="Qwen/Qwen3.5-4B", device=device, compile_decode=True)
    raise ValueError(f"Unknown latency arm: {arm}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0: Solo Clean-GPU Latency Benchmarks")
    ap.add_argument("--arms", nargs="+", default=DEFAULT_BENCH_ARMS, choices=DEFAULT_BENCH_ARMS)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--n-bench", type=int, default=100)
    ap.add_argument("--out-json", type=Path, default=Path("results/stage0/latency_stage0.json"))
    args = ap.parse_args()

    device = torch.device(args.device)
    items = load_musique_pools(split="validation", seed=42, target_k=20)[: max(args.warmup + args.n_bench, 150)]

    results: Dict[str, Any] = {}
    if args.out_json.exists():
        try:
            prev = json.loads(args.out_json.read_text(encoding="utf-8"))
            results = dict(prev.get("arms") or {})
        except Exception:
            results = {}

    for arm in args.arms:
        print(f"[LATENCY SOLO] Running {arm} on {device} (warmup={args.warmup}, n={args.n_bench})", flush=True)
        t0 = time.time()
        try:
            pred = _make_predictor(arm, device=args.device)

            def _step(it: Dict[str, Any]) -> Any:
                return pred.predict_pool(str(it["question"]), [str(c["formatted"]) for c in it["candidates"]])

            n_eff = min(args.n_bench, 40) if "decoded_listwise_4b" in arm else args.n_bench
            w_eff = min(args.warmup, 5) if "decoded_listwise" in arm else args.warmup
            res = benchmark_solo_latency(_step, items, warmup=w_eff, n_bench=n_eff, device=device)
            res["status"] = "ok"
            res["elapsed_s"] = round(time.time() - t0, 2)
            results[arm] = res
            s = res["summary"]
            print(
                f"  -> {arm}: med={s['med_ms']:.2f} ms | mean={s['mean_ms']:.2f} ms | "
                f"p90={s['p90_ms']:.2f} ms | p95={s['p95_ms']:.2f} ms",
                flush=True,
            )
            del pred
        except Exception as exc:
            results[arm] = {"status": "error", "error": repr(exc)}
            print(f"  -> {arm} ERROR: {exc!r}", flush=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        payload = {
            "benchmark": "stage0_solo_latency_d20",
            "dataset": "musique_dev_d20",
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
            "arms": results,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
