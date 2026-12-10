from __future__ import annotations

import hashlib
import json
import random
from typing import Any, Dict, Iterator, List, Sequence, Tuple

from scry.data.locks import assert_pool_no_reserve_half2


def assert_constant_k(items: Sequence[Dict[str, Any]], expected_k: int = 20) -> None:
    bad: List[Tuple[int, str, int]] = []
    for idx, it in enumerate(items):
        k = len(it.get("candidates", []))
        if k != expected_k:
            bad.append((idx, str(it.get("item_id", idx)), k))
            if len(bad) >= 5:
                break
    if bad:
        raise ValueError(
            f"Constant-K={expected_k} invariant violated on {len(bad)}+ items; "
            f"first offending (idx, item_id, K): {bad}"
        )


def assert_no_reserve_half2_in_items(items: Sequence[Dict[str, Any]]) -> None:
    assert_pool_no_reserve_half2(items, context="scry.train.schedule")


def load_stage1_training_schedule(
    seed: int,
    mix_hotpot_20k: bool = False,
    expected_k: int = 20,
) -> List[Dict[str, Any]]:
    from scry.data.schedules import build_stage1_training_schedule

    items = build_stage1_training_schedule(seed=int(seed), mix_hotpot_20k=bool(mix_hotpot_20k))
    assert_constant_k(items, expected_k=expected_k)
    assert_no_reserve_half2_in_items(items)
    return list(items)


def build_epoch_batch_indices(
    n_items: int,
    seed: int,
    epoch: int,
    batch_size: int,
    drop_last: bool = False,
) -> List[List[int]]:
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    order = list(range(int(n_items)))
    rng = random.Random(int(seed) * 100003 + int(epoch) * 7919)
    rng.shuffle(order)
    batches: List[List[int]] = []
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        if drop_last and len(chunk) < batch_size:
            break
        batches.append(chunk)
    return batches


def iter_deterministic_batches(
    items: Sequence[Dict[str, Any]],
    seed: int,
    epochs: int,
    batch_size: int,
    drop_last: bool = False,
    expected_k: int = 20,
) -> Iterator[Tuple[int, int, List[Dict[str, Any]]]]:
    assert_constant_k(items, expected_k=expected_k)
    n_items = len(items)
    for epoch in range(int(epochs)):
        batch_indices = build_epoch_batch_indices(
            n_items=n_items,
            seed=seed,
            epoch=epoch,
            batch_size=batch_size,
            drop_last=drop_last,
        )
        for step_idx, idxs in enumerate(batch_indices):
            batch = [items[i] for i in idxs]
            assert_constant_k(batch, expected_k=expected_k)
            yield epoch, step_idx, batch


def schedule_fingerprint(
    items: Sequence[Dict[str, Any]],
    seed: int,
    epochs: int,
    batch_size: int,
    drop_last: bool = False,
) -> str:
    h = hashlib.sha256()
    n_items = len(items)
    for epoch in range(int(epochs)):
        batch_indices = build_epoch_batch_indices(
            n_items=n_items,
            seed=seed,
            epoch=epoch,
            batch_size=batch_size,
            drop_last=drop_last,
        )
        for step_idx, idxs in enumerate(batch_indices):
            rec = [
                epoch,
                step_idx,
                [
                    (
                        str(items[i].get("item_id", i)),
                        str(items[i].get("dropout_mode", "")),
                        int(items[i].get("sufficient", -1)),
                        len(items[i].get("candidates", [])),
                    )
                    for i in idxs
                ],
            ]
            h.update(json.dumps(rec, separators=(",", ":")).encode("utf-8"))
            h.update(b"\n")
    return h.hexdigest()


def per_step_permutation_rng(seed: int, epoch: int, global_micro_step: int) -> random.Random:
    return random.Random((int(seed) * 1000003) ^ (int(epoch) * 9176) ^ (int(global_micro_step) * 2654435761))
