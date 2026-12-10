from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from scry.data.bm25 import STOPWORDS, FastSparseBM25, bm25_tokenize, bm25_word_idf

ADA_CFG: Dict[str, float | int | bool] = {
    "beta_sparse": 6.0,
    "alpha_mass": 0.75,
    "tau_rel": 0.15,
    "k_max": 8,
    "w_right": 2,
    "exclude_q": True,
}

GLR_BM25: Dict[str, float | int] = {
    "tau0": 1.5,
    "beta_open": 0.5,
    "beta_len": 0.05,
    "max_len": 6,
    "w_right_pre": 0,
}

GLR_BGE: Dict[str, float | int] = {
    "tau0": 1.5,
    "beta_open": 0.5,
    "beta_len": 0.05,
    "max_len": 10,
    "w_right_pre": 0,
}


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


def extract_adasparse_kept(
    question: str,
    p_texts: Sequence[str],
    cs_list: Sequence[Sequence[Tuple[int, int]]],
    attn_list: Sequence[np.ndarray],
    bm25: Optional[FastSparseBM25],
    k_max: int = 8,
    alpha_mass: float = 0.75,
    tau_rel: float = 0.15,
    w_right: int = 2,
    exclude_q: bool = True,
) -> Tuple[List[Tuple[str, float]], Dict[str, float], float]:
    q_set = set(bm25_tokenize(question))
    w_vecs = [widen_1d_right(np.asarray(a, dtype=np.float32), w_right) for a in attn_list]
    tot = float(sum(float(w.sum()) for w in w_vecs))
    if tot > 1e-12:
        w_vecs = [w / tot for w in w_vecs]

    cand_u: Dict[str, float] = {}
    for p_txt, c_spans, w_vec in zip(p_texts, cs_list, w_vecs):
        if not c_spans or w_vec.size == 0:
            continue
        for m in re.finditer(r"[a-z0-9]+", p_txt.lower()):
            ws, we = m.start(), m.end()
            word = m.group(0)
            if word in STOPWORDS or (exclude_q and word in q_set):
                continue
            best_a = 0.0
            for ti, (ts, te) in enumerate(c_spans):
                if ti >= w_vec.size:
                    break
                if te > ws and ts < we:
                    val = float(w_vec[ti])
                    if val > best_a:
                        best_a = val
                elif ts >= we:
                    break
            if best_a > 0.0:
                cand_u[word] = cand_u.get(word, 0.0) + best_a

    if not cand_u:
        return [], {}, 1.0

    scored = sorted(
        ((w, u * bm25_word_idf(bm25, w)) for w, u in cand_u.items()),
        key=lambda x: (-x[1], x[0]),
    )
    tot_imp = sum(v for _, v in scored)
    if tot_imp <= 1e-12:
        return [], cand_u, 1.0

    top1 = scored[0][1]
    kept_raw: List[Tuple[str, float]] = []
    cum = 0.0
    for w, imp in scored:
        if len(kept_raw) >= k_max:
            break
        if len(kept_raw) > 0 and (imp < tau_rel * top1 or cum >= alpha_mass * tot_imp):
            break
        kept_raw.append((w, imp))
        cum += imp

    k_tot = sum(v for _, v in kept_raw)
    kept = [(w, v / k_tot) for w, v in kept_raw] if k_tot > 1e-12 else []
    if len(kept) >= 2:
        ent = -sum(p * math.log(max(p, 1e-12)) for _, p in kept)
        h_norm = ent / math.log(len(kept))
    else:
        h_norm = 0.0
    return kept, cand_u, h_norm


def terms_from_kept(
    question: str,
    kept: Sequence[Tuple[str, float]],
    beta: float = 6.0,
) -> List[Tuple[str, float]]:
    tw: Dict[str, float] = {}
    for t in bm25_tokenize(question):
        tw[t] = tw.get(t, 0.0) + 1.0
    for w, p in kept:
        if p > 0.0:
            tw[w] = tw.get(w, 0.0) + float(beta) * float(p)
    return list(tw.items())


def build_adasparse_pruned_bm25_terms(
    question: str,
    p_texts: Sequence[str],
    cs_list: Sequence[Sequence[Tuple[int, int]]],
    attn_list: Sequence[np.ndarray],
    bm25: Optional[FastSparseBM25],
    beta_sparse: float = 6.0,
    alpha_mass: float = 0.75,
    tau_rel: float = 0.15,
    k_max: int = 8,
    w_right: int = 2,
    exclude_q: bool = True,
) -> List[Tuple[str, float]]:
    kept, _, _ = extract_adasparse_kept(
        question,
        p_texts,
        cs_list,
        attn_list,
        bm25,
        k_max=k_max,
        alpha_mass=alpha_mass,
        tau_rel=tau_rel,
        w_right=w_right,
        exclude_q=exclude_q,
    )
    return terms_from_kept(question, kept, beta=beta_sparse)


def build_classic_tfidf_prf_terms(
    question: str,
    p_texts: Sequence[str],
    bm25: Optional[FastSparseBM25],
    beta_sparse: float = 6.0,
    k_max: int = 8,
) -> List[Tuple[str, float]]:
    q_toks = bm25_tokenize(question)
    q_set = set(q_toks)
    term_w: Dict[str, float] = {}
    for t in q_toks:
        term_w[t] = term_w.get(t, 0.0) + 1.0

    tf_p: Counter[str] = Counter()
    for pt in p_texts:
        for w in bm25_tokenize(pt):
            if w not in STOPWORDS and w not in q_set:
                tf_p[w] += 1
    if not tf_p:
        return list(term_w.items())

    scored = sorted(
        ((w, tf * bm25_word_idf(bm25, w)) for w, tf in tf_p.items()),
        key=lambda x: (-x[1], x[0]),
    )[:k_max]
    tot = sum(v for _, v in scored)
    if tot > 1e-12:
        for w, v in scored:
            term_w[w] = term_w.get(w, 0.0) + float(beta_sparse) * (v / tot)
    return list(term_w.items())


def decode_glr_viterbi_span_multi(
    attn_list: Sequence[np.ndarray],
    tau0: float = 1.5,
    beta_open: float = 0.5,
    beta_len: float = 0.05,
    max_span_len: int = 10,
    w_right_pre: int = 0,
    already_log: bool = False,
) -> Tuple[int, int, int, float]:
    if len(attn_list) == 0:
        return 0, 0, 0, -1e9

    vecs: List[np.ndarray] = []
    for a in attn_list:
        af = np.asarray(a, dtype=np.float64).copy()
        if w_right_pre > 0 and af.size > 0:
            af = widen_1d_right(af, w_right_pre)
        vecs.append(af)
    if w_right_pre > 0 and not already_log:
        tot = float(sum(float(v.sum()) for v in vecs))
        if tot > 1e-12:
            vecs = [v / tot for v in vecs]

    score_vecs = [
        (v if already_log else np.log(np.clip(v, 1e-7, None)))
        for v in vecs
        if v.size > 0
    ]
    if not score_vecs:
        return 0, 0, 0, -1e9
    valid_vals = np.concatenate(score_vecs, axis=0)
    mu0 = float(np.median(valid_vals))
    mad = float(np.median(np.abs(valid_vals - mu0)))
    sigma0 = max(1.4826 * mad, float(np.std(valid_vals)) * 0.25, 1e-4)

    best_p, best_a, best_b = 0, 0, 0
    best_val = -1e18

    for p, v in enumerate(vecs):
        lp = int(v.size)
        if lp == 0:
            continue
        s_p = v if already_log else np.log(np.clip(v, 1e-7, None))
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
    already_log: bool = False,
) -> str:
    bp, ba, bb, _ = decode_glr_viterbi_span_multi(
        attn_list,
        tau0=tau0,
        beta_open=beta_open,
        beta_len=beta_len,
        max_span_len=max_len,
        w_right_pre=w_right_pre,
        already_log=already_log,
    )
    if not p_texts:
        return ""
    return extract_word_snapped_span(p_texts[bp], cs_list[bp], ba, bb)
