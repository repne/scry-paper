from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch

from scry.frozen_study.config import (
    ALL_QWEN35_TAGS,
    get_data_cache_dir,
    get_results_dir,
    get_weights_dir,
    is_offline_mode,
    resolve_model_id,
    resolve_weight_path,
)
from scry.frozen_study.prefill.cache import (
    batched_greedy_decode_with_margin,
    get_chat_parts,
    get_stop_ids,
)
from scry.frozen_study.prefill.datasets import (
    load_dataset_cell,
    load_musique_train_400,
)
from scry.frozen_study.prefill.gdn import (
    compute_gdn_exact_q_to_p_weights,
    extract_gdn_qkvgb_from_module,
)
from scry.frozen_study.prefill.hooks import (
    get_qwen35_layers,
    load_model_and_tokenizer,
)
from scry.frozen_study.prefill.probes import (
    apply_head_logistic_np,
    apply_head_model_any,
    fit_head_listnet,
    fit_head_logistic,
)
from scry.frozen_study.stats.noninferiority import compute_auroc

CACHE_U = get_data_cache_dir("run_u")
CACHE_P2 = get_data_cache_dir("phase2")
RESULTS_P2 = get_results_dir("phase2")
RESULTS_P3 = get_results_dir("phase3")
WEIGHTS_DIR = get_weights_dir()

QWEN35_MODELS: Dict[str, str] = {tag: resolve_model_id(tag) for tag in ALL_QWEN35_TAGS}
QWEN4B_HEAD_CKPT = resolve_weight_path("qwen35_4b", verify_sha256=False)


def ensure_dirs() -> None:
    CACHE_U.mkdir(parents=True, exist_ok=True)
    CACHE_P2.mkdir(parents=True, exist_ok=True)
    RESULTS_P2.mkdir(parents=True, exist_ok=True)
    RESULTS_P3.mkdir(parents=True, exist_ok=True)


def load_qwen35_model(model_tag: str, device: torch.device) -> Tuple[Any, Any, str]:
    return load_model_and_tokenizer(model_tag, device=device, dtype=torch.bfloat16)


def resolve_repobench_gz() -> Path:
    env = os.environ.get("RBW_REPOBENCH_GZ")
    if env:
        return Path(env).expanduser().resolve()
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id="tianyang/repobench-r",
            filename="data/python_cff.gz",
            repo_type="dataset",
            local_files_only=is_offline_mode(),
        )
    )


__all__ = [
    "ALL_QWEN35_TAGS",
    "CACHE_P2",
    "CACHE_U",
    "QWEN35_MODELS",
    "QWEN4B_HEAD_CKPT",
    "RESULTS_P2",
    "RESULTS_P3",
    "WEIGHTS_DIR",
    "apply_head_logistic_np",
    "apply_head_model_any",
    "batched_greedy_decode_with_margin",
    "compute_auroc",
    "compute_gdn_exact_q_to_p_weights",
    "ensure_dirs",
    "extract_gdn_qkvgb_from_module",
    "fit_head_listnet",
    "fit_head_logistic",
    "get_chat_parts",
    "get_qwen35_layers",
    "get_stop_ids",
    "load_dataset_cell",
    "load_musique_train_400",
    "load_qwen35_model",
    "resolve_model_id",
    "resolve_repobench_gz",
    "resolve_weight_path",
]
