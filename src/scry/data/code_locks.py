from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Tuple

from scry.data.locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    ReserveHalf2LockError,
    assert_no_reserve_half2,
    sha256_id_list,
)
from scry.config import get_splits_dir
from scry.data.open_corpus import get_data_cache_dir

EXPECTED_SWE_SEALED_COUNT = 407
EXPECTED_SWE_SEALED_SHA256 = "29fa3bfae55632472fed38e3cb8916c66deb049eef5e88dca9253167a3ddd18e"

EXCLUDED_CODE_TRAIN_REPOS = frozenset({"mwaskom/seaborn"})


def _swe_manifest_cache_path() -> Path:
    bundled = get_splits_dir() / "swe_sealed_manifest.json"
    if bundled.exists():
        return bundled
    return get_data_cache_dir("stage2_pools") / "swe_sealed_manifest.json"


class SWESealedLockError(RuntimeError):
    pass


class CodeDataLeakageError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_swe_sealed_manifest() -> Dict[str, Any]:
    cache_p = _swe_manifest_cache_path()
    if cache_p.exists():
        rec = json.loads(cache_p.read_text(encoding="utf-8"))
        sealed_sorted = [str(x) for x in rec["swe_sealed_ids"]]
        lite_ids = frozenset(str(x) for x in rec["swe_lite_ids"])
        ver_count = int(rec["swe_verified_count"])
    else:
        from datasets import load_dataset

        lite_ds = load_dataset("princeton-nlp/SWE-bench_Lite")["test"]
        ver_ds = load_dataset("princeton-nlp/SWE-bench_Verified")["test"]

        lite_ids = frozenset(str(x) for x in lite_ds["instance_id"])
        ver_ids = frozenset(str(x) for x in ver_ds["instance_id"])
        sealed_sorted = sorted(ver_ids - lite_ids)
        ver_count = len(ver_ids)

    if len(sealed_sorted) != EXPECTED_SWE_SEALED_COUNT:
        raise SWESealedLockError(
            f"SWE-bench sealed split count mismatch: expected {EXPECTED_SWE_SEALED_COUNT}, got {len(sealed_sorted)}"
        )

    actual_sha = sha256_id_list(sealed_sorted)
    if actual_sha != EXPECTED_SWE_SEALED_SHA256:
        raise SWESealedLockError(
            f"SWE-bench sealed split SHA-256 mismatch: expected {EXPECTED_SWE_SEALED_SHA256}, got {actual_sha}"
        )

    if not cache_p.exists():
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(
            json.dumps(
                {
                    "swe_lite_count": len(lite_ids),
                    "swe_verified_count": ver_count,
                    "swe_sealed_count": len(sealed_sorted),
                    "swe_sealed_sha256": actual_sha,
                    "swe_lite_ids": sorted(lite_ids),
                    "swe_sealed_ids": sealed_sorted,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return {
        "swe_lite_count": len(lite_ids),
        "swe_verified_count": ver_count,
        "swe_sealed_count": len(sealed_sorted),
        "swe_sealed_sha256": actual_sha,
        "swe_lite_ids": lite_ids,
        "swe_sealed_ids": frozenset(sealed_sorted),
    }


def get_swe_sealed_ids() -> frozenset[str]:
    return load_swe_sealed_manifest()["swe_sealed_ids"]


def assert_no_swe_sealed(item_ids: Iterable[Any], context: str = "") -> None:
    locked = get_swe_sealed_ids()
    hits = [str(x) for x in item_ids if str(x) in locked]
    if hits:
        ctx = f" [{context}]" if context else ""
        raise SWESealedLockError(
            f"SEALED CODE SPLIT VIOLATION{ctx}: detected {len(hits)} `SWE-bench_Verified \\ SWE-bench_Lite` "
            f"ID(s) (SHA-256 {EXPECTED_SWE_SEALED_SHA256[:16]}...): sample={hits[:5]}"
        )


def assert_stage2_locks(item_ids: Iterable[Any], context: str = "") -> None:
    id_list = [str(x) for x in item_ids]
    assert_no_reserve_half2(id_list, context=context)
    assert_no_swe_sealed(id_list, context=context)


def assert_pool_stage2_locks(items: Sequence[Dict[str, Any]], context: str = "") -> None:
    ids = []
    for it in items:
        ids.append(str(it.get("item_id", "")))
        meta = it.get("meta") or {}
        if "instance_id" in meta:
            ids.append(str(meta["instance_id"]))
    assert_stage2_locks(ids, context=context)


def is_excluded_code_train_repo(repo_name: str) -> bool:
    low = str(repo_name or "").strip().lower()
    if not low:
        return False
    if low in EXCLUDED_CODE_TRAIN_REPOS:
        return True
    return "seaborn" in low


def assert_no_excluded_train_repos(items: Sequence[Dict[str, Any]], context: str = "code_train") -> None:
    bad = []
    for it in items:
        meta = it.get("meta") or {}
        repo = str(it.get("repo_name") or meta.get("repo_name") or meta.get("repo") or "")
        if is_excluded_code_train_repo(repo):
            bad.append((str(it.get("item_id", "")), repo))
        for c in it.get("candidates") or []:
            c_repo = str(c.get("repo_name") or "")
            if is_excluded_code_train_repo(c_repo) or "mwaskom/seaborn" in str(c.get("title", "")).lower():
                bad.append((str(it.get("item_id", "")), c_repo or str(c.get("title", ""))))
    if bad:
        raise CodeDataLeakageError(
            f"EXCLUDED REPO LEAKAGE [{context}]: detected {len(bad)} forbidden train repo entries "
            f"(sample={bad[:5]})"
        )
