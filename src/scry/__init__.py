from __future__ import annotations

from typing import Any

from scry.config import (
    MODEL_HUB_IDS,
    get_artifacts_dir,
    get_ckpt_dir,
    get_data_cache_dir,
    get_frozen_results_dir,
    get_frozen_weights_dir,
    get_repo_root,
    get_scry_results_dir,
    load_json_artifact,
    resolve_frozen_weight_path,
    resolve_model_id,
    resolve_split_manifest_path,
    sha256_file,
)

__version__ = "0.1.0"
__all__ = [
    "MODEL_HUB_IDS",
    "ScryRouter",
    "__version__",
    "get_artifacts_dir",
    "get_ckpt_dir",
    "get_data_cache_dir",
    "get_frozen_results_dir",
    "get_frozen_weights_dir",
    "get_repo_root",
    "get_scry_results_dir",
    "load_json_artifact",
    "resolve_frozen_weight_path",
    "resolve_model_id",
    "resolve_split_manifest_path",
    "sha256_file",
]


def __getattr__(name: str) -> Any:
    if name == "ScryRouter":
        from scry.sdk.router import ScryRouter

        return ScryRouter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
