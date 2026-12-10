from __future__ import annotations

import math
import re
import time
from array import array
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "did", "do", "does",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his", "how", "i", "if",
    "in", "into", "is", "it", "its", "of", "on", "or", "she", "that", "the", "their", "them",
    "there", "these", "they", "this", "to", "was", "we", "were", "what", "when", "where",
    "which", "who", "whom", "whose", "why", "will", "with", "would", "you", "your",
}


def bm25_tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


class FastSparseBM25:
    def __init__(self, docs: Sequence[str], k1: float = 1.5, b: float = 0.75, verbose: bool = False):
        t0 = time.time()
        self.k1 = float(k1)
        self.b = float(b)
        self.n_docs = len(docs)
        doc_lens = np.zeros(self.n_docs, dtype=np.float32)

        inv_ids: Dict[str, array] = {}
        inv_tfs: Dict[str, array] = {}
        for i, d in enumerate(docs):
            toks = bm25_tokenize(d)
            doc_lens[i] = len(toks)
            for term, tf in Counter(toks).items():
                arr_i = inv_ids.get(term)
                if arr_i is None:
                    arr_i = array("I")
                    arr_t = array("H")
                    inv_ids[term] = arr_i
                    inv_tfs[term] = arr_t
                else:
                    arr_t = inv_tfs[term]
                arr_i.append(i)
                arr_t.append(min(tf, 65535))

        self.avgdl = float(doc_lens.mean()) if self.n_docs else 1.0
        # Precompute per-posting BM25 weights so query scoring reduces to a sparse scatter-add into self._scores.
        self.postings: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        for term in list(inv_ids.keys()):
            arr_i = inv_ids.pop(term)
            arr_t = inv_tfs.pop(term)
            d_ids = np.frombuffer(arr_i, dtype=np.uint32).astype(np.int32, copy=False)
            tfs = np.frombuffer(arr_t, dtype=np.uint16).astype(np.float32)
            df = int(d_ids.size)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            dls = doc_lens[d_ids]
            denom = tfs + self.k1 * (1.0 - self.b + self.b * dls / self.avgdl)
            contrib = (idf * (tfs * (self.k1 + 1.0)) / denom).astype(np.float32)
            self.postings[term] = (d_ids, contrib)
        del inv_ids, inv_tfs, doc_lens
        self._scores = np.zeros(self.n_docs, dtype=np.float32)
        if verbose:
            print(
                f"[FastSparseBM25] Indexed {self.n_docs:,} docs | vocab={len(self.postings):,} | "
                f"avgdl={self.avgdl:.1f} in {time.time() - t0:.1f}s",
                flush=True,
            )

    def score_all_weighted(
        self,
        term_weights: Sequence[Tuple[str, float]],
        exclude: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        scores = self._scores
        scores.fill(0.0)
        for term, wt in term_weights:
            if wt <= 0.0:
                continue
            p = self.postings.get(term)
            if p is not None:
                scores[p[0]] += float(wt) * p[1]
        if exclude:
            for ex in exclude:
                idx = int(ex)
                if 0 <= idx < self.n_docs:
                    scores[idx] = -1e9
        return scores.copy()

    def search_weighted_topk(
        self,
        term_weights: Sequence[Tuple[str, float]],
        k: int = 2,
        exclude: Optional[Sequence[int]] = None,
    ) -> List[int]:
        if self.n_docs == 0 or k <= 0:
            return []
        scores = self._scores
        scores.fill(0.0)
        for term, wt in term_weights:
            if wt <= 0.0:
                continue
            p = self.postings.get(term)
            if p is not None:
                scores[p[0]] += float(wt) * p[1]
        if exclude:
            for ex in exclude:
                idx = int(ex)
                if 0 <= idx < self.n_docs:
                    scores[idx] = -1e9
        k_eff = min(k, self.n_docs)
        top_idx = np.argpartition(scores, -k_eff)[-k_eff:]
        order = sorted(
            (int(x) for x in top_idx),
            key=lambda d: (-float(scores[d]), d),
        )
        return order

    def search_text_topk(
        self,
        query: str,
        k: int = 2,
        exclude: Optional[Sequence[int]] = None,
    ) -> List[int]:
        counts = Counter(bm25_tokenize(query))
        return self.search_weighted_topk(
            [(t, float(c)) for t, c in counts.items()],
            k=k,
            exclude=exclude,
        )


def bm25_word_idf(
    bm25: Optional[FastSparseBM25],
    word: str,
    fallback_df_map: Optional[Dict[str, int]] = None,
    n_docs: int = 1,
) -> float:
    if bm25 is not None:
        p = bm25.postings.get(word)
        df = int(p[0].size) if p is not None else 0
        nd = bm25.n_docs
    elif fallback_df_map is not None:
        df = int(fallback_df_map.get(word, 0))
        nd = max(2, n_docs)
    else:
        return 0.5 if word in STOPWORDS else 5.0
    return math.log(1.0 + (nd - df + 0.5) / (df + 0.5))


def build_df_map(docs: Sequence[str]) -> Dict[str, int]:
    df: Dict[str, int] = {}
    for d in docs:
        for w in set(bm25_tokenize(d)):
            df[w] = df.get(w, 0) + 1
    return df


def search_bm25_topL_scores(
    bm25: FastSparseBM25,
    term_weights: Sequence[Tuple[str, float]],
    L: int = 50,
    exclude: Optional[Sequence[int]] = None,
) -> List[Tuple[int, float]]:
    if bm25.n_docs == 0 or L <= 0:
        return []
    scores = bm25._scores
    scores.fill(0.0)
    for term, wt in term_weights:
        if wt <= 0.0:
            continue
        p = bm25.postings.get(term)
        if p is not None:
            scores[p[0]] += float(wt) * p[1]
    if exclude:
        for ex in exclude:
            idx = int(ex)
            if 0 <= idx < bm25.n_docs:
                scores[idx] = -1e9
    l_eff = min(L, bm25.n_docs)
    idx = np.argpartition(scores, -l_eff)[-l_eff:]
    ordered = sorted(
        (int(d) for d in idx if scores[d] > -1e8),
        key=lambda d: (-float(scores[d]), d),
    )
    return [(d, float(scores[d])) for d in ordered]


def score_pool_bm25(query: str, candidates: Sequence[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
    if not candidates:
        return []
    bm = FastSparseBM25(candidates, k1=k1, b=b, verbose=False)
    counts = Counter(bm25_tokenize(query))
    sc = bm.score_all_weighted([(t, float(c)) for t, c in counts.items()])
    return [float(x) for x in sc.tolist()]


def build_weighted_added_bm25_terms(
    question: str,
    added_text: str,
    mode: str = "per_term",
    weight_val: float = 4.0,
) -> List[Tuple[str, float]]:
    term_w: Dict[str, float] = {}
    for t in bm25_tokenize(question):
        term_w[t] = term_w.get(t, 0.0) + 1.0
    a_toks = bm25_tokenize(added_text)
    if a_toks:
        per_tok = (float(weight_val) / len(a_toks)) if mode == "total_mass" else float(weight_val)
        for t in a_toks:
            term_w[t] = term_w.get(t, 0.0) + per_tok
    return list(term_w.items())
