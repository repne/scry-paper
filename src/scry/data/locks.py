from __future__ import annotations

import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

from scry.config import resolve_split_manifest_path

EXPECTED_DEV_1500_COUNT = 1500
EXPECTED_DEV_1500_SHA256 = "f77e02e0a912924318abead6fdf05a95fc192d2888052348dc612604405a08e9"

EXPECTED_CONFIRM_HALF1_COUNT = 2642
EXPECTED_CONFIRM_HALF1_SHA256 = "10002d5dd0f38db8ce197ff853e92c8bda0e8946a6f31950cf86caf02f117c50"

EXPECTED_RESERVE_HALF2_COUNT = 2643
EXPECTED_RESERVE_HALF2_SHA256 = "764c8d83d2ed2544216c1b0bb67baeb85b191248f8703cf7f6e9902608236a44"


class ReserveHalf2LockError(RuntimeError):
    pass


class DataLeakageError(RuntimeError):
    pass


def sha256_id_list(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(str(x) for x in ids).encode("utf-8")).hexdigest()


def _resolve_split_manifest_path() -> Path:
    return resolve_split_manifest_path("wave3_2wiki_split_ids.json")


@lru_cache(maxsize=1)
def load_split_manifest() -> Dict[str, Any]:
    manifest_p = _resolve_split_manifest_path()
    rec = json.loads(manifest_p.read_text(encoding="utf-8"))

    dev_ids = [str(x) for x in rec["dev_1500_ids"]]
    confirm_ids = [str(x) for x in rec["confirm_half1_ids"]]
    reserve_ids = [str(x) for x in rec["reserve_half2_ids"]]

    if len(dev_ids) != EXPECTED_DEV_1500_COUNT:
        raise ReserveHalf2LockError(
            f"dev_1500 count mismatch: expected {EXPECTED_DEV_1500_COUNT}, got {len(dev_ids)}"
        )
    if len(confirm_ids) != EXPECTED_CONFIRM_HALF1_COUNT:
        raise ReserveHalf2LockError(
            f"confirm_half1 count mismatch: expected {EXPECTED_CONFIRM_HALF1_COUNT}, got {len(confirm_ids)}"
        )
    if len(reserve_ids) != EXPECTED_RESERVE_HALF2_COUNT:
        raise ReserveHalf2LockError(
            f"reserve_half2 count mismatch: expected {EXPECTED_RESERVE_HALF2_COUNT}, got {len(reserve_ids)}"
        )

    dev_sha = sha256_id_list(dev_ids)
    confirm_sha = sha256_id_list(confirm_ids)
    reserve_sha = sha256_id_list(reserve_ids)

    if dev_sha != EXPECTED_DEV_1500_SHA256:
        raise ReserveHalf2LockError(
            f"dev_1500 SHA-256 mismatch: expected {EXPECTED_DEV_1500_SHA256}, got {dev_sha}"
        )
    if confirm_sha != EXPECTED_CONFIRM_HALF1_SHA256:
        raise ReserveHalf2LockError(
            f"confirm_half1 SHA-256 mismatch: expected {EXPECTED_CONFIRM_HALF1_SHA256}, got {confirm_sha}"
        )
    if reserve_sha != EXPECTED_RESERVE_HALF2_SHA256:
        raise ReserveHalf2LockError(
            f"reserve_half2 SHA-256 mismatch: expected {EXPECTED_RESERVE_HALF2_SHA256}, got {reserve_sha}"
        )

    s_dev, s_conf, s_res = set(dev_ids), set(confirm_ids), set(reserve_ids)
    if (s_dev & s_res) or (s_conf & s_res) or (s_dev & s_conf):
        raise ReserveHalf2LockError("Manifest splits are not mutually disjoint!")

    return {
        "manifest_path": str(manifest_p),
        "dev_1500_ids": tuple(dev_ids),
        "confirm_half1_ids": tuple(confirm_ids),
        "reserve_half2_ids": tuple(reserve_ids),
        "reserve_half2_set": frozenset(reserve_ids),
        "sha256": {
            "dev_1500_ids": dev_sha,
            "confirm_half1_ids": confirm_sha,
            "reserve_half2_ids": reserve_sha,
        },
    }


def get_reserve_half2_ids() -> frozenset[str]:
    return load_split_manifest()["reserve_half2_set"]


def get_dev_1500_ids() -> List[str]:
    return list(load_split_manifest()["dev_1500_ids"])


def get_confirm_half1_ids() -> List[str]:
    return list(load_split_manifest()["confirm_half1_ids"])


def assert_no_reserve_half2(item_ids: Iterable[Any], context: str = "") -> None:
    locked = get_reserve_half2_ids()
    hits = [str(x) for x in item_ids if str(x) in locked]
    if hits:
        sample = hits[:5]
        ctx = f" [{context}]" if context else ""
        raise ReserveHalf2LockError(
            f"SEALED SPLIT VIOLATION{ctx}: detected {len(hits)} `reserve_half2` item ID(s) "
            f"(SHA-256 {EXPECTED_RESERVE_HALF2_SHA256[:16]}...): sample={sample}"
        )


def assert_pool_no_reserve_half2(items: Sequence[Dict[str, Any]], context: str = "") -> None:
    assert_no_reserve_half2((str(it.get("item_id", "")) for it in items), context=context)


def assert_no_id_overlap(
    ids_a: Iterable[Any],
    ids_b: Iterable[Any],
    label_a: str = "split_a",
    label_b: str = "split_b",
) -> None:
    sa = {str(x) for x in ids_a}
    sb = {str(x) for x in ids_b}
    inter = sa & sb
    if inter:
        raise DataLeakageError(
            f"Item-ID overlap between {label_a} and {label_b}: {len(inter)} overlapping IDs "
            f"(sample={sorted(inter)[:5]})"
        )


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "").strip().lower())


def _paragraph_fingerprint(cand: Dict[str, Any]) -> Tuple[str, str]:
    title = _norm_ws(cand.get("title", ""))
    text = _norm_ws(cand.get("text", ""))
    if not text and "formatted" in cand:
        fmt = str(cand["formatted"])
        if ":" in fmt:
            t_part, b_part = fmt.split(":", 1)
            title = title or _norm_ws(t_part)
            text = _norm_ws(b_part)
        else:
            text = _norm_ws(fmt)
    return title, text


def extract_gold_paragraph_fingerprints(items: Sequence[Dict[str, Any]]) -> Tuple[Set[Tuple[str, str]], Set[str]]:
    pairs: Set[Tuple[str, str]] = set()
    texts: Set[str] = set()
    for it in items:
        cands = it.get("candidates") or []
        for idx in it.get("gold_indices") or []:
            if 0 <= int(idx) < len(cands):
                t, b = _paragraph_fingerprint(cands[int(idx)])
                pairs.add((t, b))
                if b:
                    texts.add(b)
    return pairs, texts


def assert_zero_gold_paragraph_overlap(
    train_items: Sequence[Dict[str, Any]],
    dev_items: Sequence[Dict[str, Any]],
    context: str = "train_vs_dev",
) -> None:
    tr_pairs, tr_texts = extract_gold_paragraph_fingerprints(train_items)
    dv_pairs, dv_texts = extract_gold_paragraph_fingerprints(dev_items)
    pair_overlap = tr_pairs & dv_pairs
    text_overlap = tr_texts & dv_texts
    if pair_overlap or text_overlap:
        sample = sorted(pair_overlap)[:3] if pair_overlap else sorted(text_overlap)[:3]
        raise DataLeakageError(
            f"GOLD PARAGRAPH OVERLAP [{context}]: "
            f"pair_overlap={len(pair_overlap)}, text_overlap={len(text_overlap)}, sample={sample}"
        )


def assert_constant_pool_size(
    items: Sequence[Dict[str, Any]],
    expected_k: int = 20,
    context: str = "",
) -> None:
    bad = [
        (i, it.get("item_id"), len(it.get("candidates") or []))
        for i, it in enumerate(items)
        if len(it.get("candidates") or []) != expected_k
    ]
    if bad:
        ctx = f" [{context}]" if context else ""
        raise ValueError(
            f"Constant-K={expected_k} invariant violated{ctx}: {len(bad)} items with wrong size "
            f"(first 5: {bad[:5]})"
        )
