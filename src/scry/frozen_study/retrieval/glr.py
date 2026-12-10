from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

GLR_BM25 = {"tau0": 1.5, "beta_open": 0.5, "beta_len": 0.05, "max_len": 6, "w_right_pre": 0}
GLR_BGE = {"tau0": 1.5, "beta_open": 0.5, "beta_len": 0.05, "max_len": 10, "w_right_pre": 0}


def widen_1d_right(a: np.ndarray, w: int) -> np.ndarray:
    if w <= 0 or a.size == 0:
        return a.copy()
    out = a.copy()
    for d in range(1, w + 1):
        if d < a.size:
            out[d:] = np.maximum(out[d:], a[:-d])
    return out


def extract_word_snapped_span(
    passage: str,
    char_spans: Sequence[Tuple[int, int]],
    a: int,
    b: int,
) -> str:
    if not char_spans:
        return ""
    a = max(0, min(a, len(char_spans) - 1))
    b = max(a, min(b, len(char_spans) - 1))
    cs = int(char_spans[a][0])
    ce = int(char_spans[b][1])
    n_c = len(passage)
    cs = max(0, min(cs, n_c))
    ce = max(cs, min(ce, n_c))
    while cs > 0 and passage[cs - 1].isalnum():
        cs -= 1
    while ce < n_c and passage[ce].isalnum():
        ce += 1
    return passage[cs:ce].strip(" \t\n\r.,;:!?\"'()[]{}")


def decode_glr_viterbi_span_1d(
    scores: np.ndarray,
    valid_mask: np.ndarray,
    lp: int,
    tau0: float = 1.5,
    beta_open: float = 0.5,
    beta_len: float = 0.05,
    eta_cos: float = 0.0,
    v_unit: Optional[np.ndarray] = None,
    max_span_len: int = 10,
) -> Tuple[int, int, int, float]:
    valid_vals = scores[valid_mask]
    if valid_vals.size == 0:
        return 0, 0, 0, -1e9

    mu0 = float(np.median(valid_vals))
    mad = float(np.median(np.abs(valid_vals - mu0)))
    sigma0 = max(1.4826 * mad, float(np.std(valid_vals)) * 0.25, 1e-4)

    best_p, best_a, best_b = 0, 0, 0
    best_val = -1e18

    for p in (0, 1):
        off = p * lp
        m_p = valid_mask[off : off + lp]
        idxs = np.flatnonzero(m_p)
        if idxs.size == 0:
            continue
        s_p = scores[off : off + lp]
        ell = (s_p - mu0) / sigma0 - tau0

        adj_cos = None
        if eta_cos != 0.0 and v_unit is not None:
            vp = v_unit[off : off + lp]
            adj_cos = np.zeros(lp, dtype=np.float64)
            adj_cos[1:] = np.sum(vp[:-1] * vp[1:], axis=-1)

        prev_dp = -1e18
        prev_start = -1
        for pos_idx in idxs:
            t = int(pos_idx)
            open_val = -beta_open + float(ell[t])
            can_extend = (prev_start >= 0) and (t > 0) and bool(m_p[t - 1])
            if can_extend and (t - prev_start + 1 <= max_span_len):
                cont_bonus = float(eta_cos * adj_cos[t]) if adj_cos is not None else 0.0
                ext_val = prev_dp + float(ell[t]) + cont_bonus - beta_len
                if ext_val >= open_val:
                    cur_dp = ext_val
                    cur_start = prev_start
                else:
                    cur_dp = open_val
                    cur_start = t
            elif can_extend:
                cur_dp = open_val
                cur_start = t
                run_sum = float(ell[t])
                for a_cand in range(t - 1, max(-1, t - max_span_len), -1):
                    if not bool(m_p[a_cand]):
                        break
                    cont_bonus = float(eta_cos * adj_cos[a_cand + 1]) if adj_cos is not None else 0.0
                    run_sum += float(ell[a_cand]) + cont_bonus - beta_len
                    cand_val = -beta_open + run_sum
                    if cand_val > cur_dp:
                        cur_dp = cand_val
                        cur_start = a_cand
            else:
                cur_dp = open_val
                cur_start = t

            if cur_dp > best_val:
                best_val = cur_dp
                best_p = p
                best_a = cur_start
                best_b = t

            prev_dp = cur_dp
            prev_start = cur_start

    return best_p, best_a, best_b, float(best_val)


def decode_glr_viterbi_span_multi(
    attn_list: Sequence[np.ndarray],
    tau0: float = 1.5,
    beta_open: float = 0.5,
    beta_len: float = 0.05,
    max_span_len: int = 10,
    w_right_pre: int = 0,
) -> Tuple[int, int, int, float]:
    if len(attn_list) == 0:
        return 0, 0, 0, -1e9

    vecs: List[np.ndarray] = []
    for a in attn_list:
        af = a.astype(np.float64, copy=True)
        if w_right_pre > 0 and af.size > 0:
            af = widen_1d_right(af, w_right_pre)
        vecs.append(af)
    if w_right_pre > 0:
        tot = float(sum(float(v.sum()) for v in vecs))
        if tot > 1e-12:
            vecs = [v / tot for v in vecs]

    log_vecs = [np.log(np.clip(v, 1e-7, None)) for v in vecs if v.size > 0]
    if not log_vecs:
        return 0, 0, 0, -1e9
    valid_vals = np.concatenate(log_vecs, axis=0)
    mu0 = float(np.median(valid_vals))
    mad = float(np.median(np.abs(valid_vals - mu0)))
    sigma0 = max(1.4826 * mad, float(np.std(valid_vals)) * 0.25, 1e-4)

    best_p, best_a, best_b = 0, 0, 0
    best_val = -1e18

    for p, v in enumerate(vecs):
        lp = int(v.size)
        if lp == 0:
            continue
        s_p = np.log(np.clip(v, 1e-7, None))
        ell = (s_p - mu0) / sigma0 - tau0

        prev_dp = -1e18
        prev_start = -1
        for t in range(lp):
            open_val = -beta_open + float(ell[t])
            can_extend = (prev_start >= 0) and (t > 0)
            if can_extend and (t - prev_start + 1 <= max_span_len):
                ext_val = prev_dp + float(ell[t]) - beta_len
                if ext_val >= open_val:
                    cur_dp = ext_val
                    cur_start = prev_start
                else:
                    cur_dp = open_val
                    cur_start = t
            elif can_extend:
                cur_dp = open_val
                cur_start = t
                run_sum = float(ell[t])
                for a_cand in range(t - 1, max(-1, t - max_span_len), -1):
                    run_sum += float(ell[a_cand]) - beta_len
                    cand_val = -beta_open + run_sum
                    if cand_val > cur_dp:
                        cur_dp = cand_val
                        cur_start = a_cand
            else:
                cur_dp = open_val
                cur_start = t

            if cur_dp > best_val:
                best_val = cur_dp
                best_p = p
                best_a = cur_start
                best_b = t

            prev_dp = cur_dp
            prev_start = cur_start

    return best_p, best_a, best_b, float(best_val)


def decode_glr_text_span_multi(
    p_texts: Sequence[str],
    cs_list: Sequence[Sequence[Tuple[int, int]]],
    attn_list: Sequence[np.ndarray],
    tau0: float = 1.5,
    beta_open: float = 0.5,
    beta_len: float = 0.05,
    max_len: int = 6,
    w_right_pre: int = 0,
) -> str:
    bp, ba, bb, _ = decode_glr_viterbi_span_multi(
        attn_list,
        tau0=tau0,
        beta_open=beta_open,
        beta_len=beta_len,
        max_span_len=max_len,
        w_right_pre=w_right_pre,
    )
    return extract_word_snapped_span(p_texts[bp], cs_list[bp], ba, bb)


def pool_causal_tail_span(
    v_flat: torch.Tensor,
    lp: int,
    p: int,
    a: int,
    b: int,
    alpha: float = 0.0,
) -> torch.Tensor:
    off = p * lp
    seg = v_flat[off + a : off + b + 1].float()
    L = int(seg.shape[0])
    if L == 1 or abs(alpha) < 1e-8:
        vec = seg.mean(dim=0)
    else:
        pos = torch.linspace(0.0, 1.0, steps=L, device=seg.device, dtype=torch.float32)
        w = torch.exp(alpha * pos)
        w = w / w.sum().clamp(min=1e-12)
        vec = torch.matmul(w.unsqueeze(0), seg).squeeze(0)
    return F.normalize(vec, p=2, dim=-1, eps=1e-6)
