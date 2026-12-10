from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

MODEL_HUB_IDS: Dict[str, str] = {
    "qwen35_0.8b": "Qwen/Qwen3.5-0.8B",
    "qwen35_2b": "Qwen/Qwen3.5-2B",
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
    "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral7b_v03": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen4_35b_a3b": "Qwen/Qwen4-35B-A3B",
    "bge_m3": "BAAI/bge-m3",
    "bge_reranker_v2_m3": "BAAI/bge-reranker-v2-m3",
    "jina_reranker_v3": "jinaai/jina-reranker-v3",
}

ALL_QWEN35_TAGS = ("qwen35_0.8b", "qwen35_2b", "qwen35_4b", "qwen35_9b")
WAVE3_MODEL_TAGS = ("qwen35_4b", "llama31_8b", "mistral7b_v03")

BUNDLED_FROZEN_WEIGHT_FILES: Dict[str, str] = {
    "qwen35_0.8b": "head_weights_qwen35_0.8b_400.pt",
    "qwen35_2b": "head_weights_qwen35_2b_400.pt",
    "qwen35_4b": "qwen35_4b_standalone_129_chathdr.pt",
    "qwen35_9b": "head_weights_qwen35_9b_400.pt",
    "llama31_8b": "llama31_8b_standalone_1024_chathdr.pt",
    "mistral7b_v03": "mistral7b_v03_standalone_1024_chathdr.pt",
}

PREREGISTERED_FROZEN_WEIGHT_SHA256: Dict[str, str] = {
    "qwen35_4b": "82d81c6ff379738b0b9e54ab7dfee510dc14ab6318a999de3f07613659dfded8",
    "llama31_8b": "c968af565502fb54c965238d5e88a9c7b46d0185ba1ae22a0c20bae3b11b226a",
    "mistral7b_v03": "3efa02d3bef295483da08add100c0c7bd269401b1e602edf45758a844a8ebe59",
}


def get_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parents[2], Path.cwd()):
        if (candidate / "artifacts").is_dir():
            return candidate
    return here.parents[2]


def get_artifacts_dir() -> Path:
    env = os.environ.get("SCRY_ARTIFACTS_DIR") or os.environ.get("RBW_ARTIFACTS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return get_repo_root() / "artifacts"


def get_splits_dir() -> Path:
    return get_artifacts_dir() / "splits"


def get_frozen_weights_dir() -> Path:
    return get_artifacts_dir() / "frozen_weights"


def get_frozen_results_dir(subdir: Optional[str] = None) -> Path:
    env = os.environ.get("RBW_RESULTS_DIR")
    base = Path(env).expanduser().resolve() if env else (get_artifacts_dir() / "frozen_results")
    return (base / subdir) if subdir else base


def get_scry_results_dir(subdir: Optional[str] = None) -> Path:
    env = os.environ.get("SCRY_RESULTS_DIR")
    base = Path(env).expanduser().resolve() if env else (get_artifacts_dir() / "scry_results")
    return (base / subdir) if subdir else base


def get_ckpt_dir(subdir: Optional[str] = None) -> Path:
    env = os.environ.get("SCRY_CKPT_DIR")
    base = Path(env).expanduser().resolve() if env else (get_repo_root() / "checkpoints")
    return (base / subdir) if subdir else base


def get_data_cache_dir(subdir: Optional[str] = None) -> Path:
    env = os.environ.get("SCRY_DATA_CACHE") or os.environ.get("RBW_DATA_CACHE")
    base = Path(env).expanduser().resolve() if env else (get_repo_root() / ".cache" / "scry")
    return (base / subdir) if subdir else base


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json_artifact(path: Path) -> Any:
    p = Path(path)
    if p.exists():
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as f:
                return json.load(f)
        return json.loads(p.read_text(encoding="utf-8"))
    gz = Path(str(p) + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return json.load(f)
    raise FileNotFoundError(f"Artifact not found: {p} (nor {gz})")


def is_offline_mode() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("HF_DATASETS_OFFLINE", "").strip() in ("1", "true", "True")
    )


def resolve_model_id(model_tag: str) -> str:
    # Honor SCRY_MODEL_<TAG> / SCRY_MODEL_DIR overrides (plus legacy RBW_* vars for frozen_study scripts).
    if model_tag not in MODEL_HUB_IDS:
        return model_tag

    norm = model_tag.upper().replace(".", "_").replace("-", "_")
    for prefix in ("SCRY_MODEL_", "RBW_MODEL_"):
        direct = os.environ.get(prefix + norm)
        if direct:
            return str(Path(direct).expanduser().resolve())

    hub_id = MODEL_HUB_IDS[model_tag]
    for env_var in ("SCRY_MODEL_DIR", "RBW_MODEL_DIR"):
        model_dir = os.environ.get(env_var)
        if model_dir:
            root = Path(model_dir).expanduser().resolve()
            short_name = hub_id.split("/")[-1]
            for cand in (root / model_tag, root / short_name, root / hub_id):
                if cand.exists():
                    return str(cand)

    return hub_id


def resolve_frozen_weight_path(model_tag: str, verify_sha256: bool = True) -> Path:
    if model_tag not in BUNDLED_FROZEN_WEIGHT_FILES:
        raise KeyError(f"Unknown model_tag for bundled frozen probe weights: {model_tag!r}")
    path = get_frozen_weights_dir() / BUNDLED_FROZEN_WEIGHT_FILES[model_tag]
    if not path.exists():
        raise FileNotFoundError(f"Bundled frozen probe weight file not found: {path}")
    if verify_sha256 and model_tag in PREREGISTERED_FROZEN_WEIGHT_SHA256:
        expected = PREREGISTERED_FROZEN_WEIGHT_SHA256[model_tag]
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
            )
    return path


def resolve_split_manifest_path(filename: str = "wave3_2wiki_split_ids.json") -> Path:
    if filename == "wave3_2wiki_split_ids.json":
        env_p = os.environ.get("SCRY_SPLIT_MANIFEST") or os.environ.get("RBW_SPLIT_MANIFEST")
        if env_p:
            p = Path(env_p).expanduser().resolve()
            if p.exists():
                return p
    bundled = get_splits_dir() / filename
    if bundled.exists():
        return bundled
    raise FileNotFoundError(f"Split manifest not found: {bundled}")


def load_hf_dataset(repo: str, config: Optional[str] = None, **kwargs: Any) -> Any:
    from datasets import load_dataset

    return load_dataset(repo, config, **kwargs) if config else load_dataset(repo, **kwargs)
