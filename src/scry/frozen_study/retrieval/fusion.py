from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np


def fuse_shafer76_ds_with_rel(
    res1: Sequence[Tuple[int, float]],
    res2: Sequence[Tuple[int, float]],
    tau: float = 2.0,
) -> Tuple[List[Tuple[int, float]], float, float]:
    all_docs = list({d for d, _ in res1} | {d for d, _ in res2})
    if not all_docs:
        return [], 0.05, 0.05

    def _bpa(res: Sequence[Tuple[int, float]]) -> Tuple[Dict[int, float], float]:
        if not res:
            return {d: 0.0 for d in all_docs}, 0.05
        rmap = dict(res)
        smin = res[-1][1]
        arr = np.array([rmap.get(d, smin) for d in all_docs], dtype=np.float64)
        std = float(arr.std()) + 1e-6
        z = (arr - float(arr.mean())) / (std * tau)
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        ent = -float(np.sum(p * np.log(np.clip(p, 1e-12, None))))
        r = min(0.95, max(0.05, 1.0 - ent / max(1e-6, math.log(max(len(all_docs), 2)))))
        return {all_docs[i]: float(r * p[i]) for i in range(len(all_docs))}, r

    m1, r1 = _bpa(res1)
    m2, r2 = _bpa(res2)
    # Shafer (1976) combination with entropy-based ignorance mass (1 - r_i).
    scored = [(d, m1[d] * m2[d] + (1.0 - r2) * m1[d] + (1.0 - r1) * m2[d]) for d in all_docs]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored, r1, r2


def dual_view_fuse_topk(
    res1: Sequence[Tuple[int, float]],
    res2: Sequence[Tuple[int, float]],
    k: int = 2,
    w1: float = 0.5,
    k0: float = 20.0,
    lam_s: float = 0.5,
) -> List[int]:
    m1 = res1[0][1] if res1 and res1[0][1] > 0 else 1.0
    m2 = res2[0][1] if res2 and res2[0][1] > 0 else 1.0
    d1 = {doc: (r + 1, sc / m1) for r, (doc, sc) in enumerate(res1)}
    d2 = {doc: (r + 1, sc / m2) for r, (doc, sc) in enumerate(res2)}
    all_docs = set(d1.keys()) | set(d2.keys())
    fused: List[Tuple[int, float]] = []
    for doc in all_docs:
        v1 = (1.0 / (k0 + d1[doc][0]) + lam_s * d1[doc][1]) if doc in d1 else 0.0
        v2 = (1.0 / (k0 + d2[doc][0]) + lam_s * d2[doc][1]) if doc in d2 else 0.0
        fused.append((doc, w1 * v1 + (1.0 - w1) * v2))
    fused.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in fused[:k]]
