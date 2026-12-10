from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

FEWSHOT_D1 = (
    "Answer the question with ONLY the exact short answer (entity name, date, or number), nothing else.\n\n"
    "Question: Who directed the film Inception?\nAnswer: Christopher Nolan\n\n"
    "Question: In what year was the Eiffel Tower completed?\nAnswer: 1889\n\n"
    "Question: What is the capital of Portugal?\nAnswer: Lisbon\n\n"
)

FEWSHOT_D2A = (
    "Answer the comparison question with ONLY the exact short answer (entity name, yes, or no), nothing else.\n\n"
    "Question: Which film came out earlier, Jaws or Titanic?\nAnswer: Jaws\n\n"
    "Question: Are both Paris and Lyon located in the same country?\nAnswer: yes\n\n"
    "Question: Who was born later, Albert Einstein or Isaac Newton?\nAnswer: Albert Einstein\n\n"
)

FEWSHOT_D2B = (
    "Answer the multi-hop question with ONLY the exact short answer (entity name, date, or number), nothing else.\n\n"
    "Question: What is the capital of the country where the inventor of the telephone was born?\nAnswer: Edinburgh\n\n"
    "Question: Who is the spouse of the director of Titanic?\nAnswer: Suzy Amis\n\n"
    "Question: In what year was the university attended by the author of 1984 founded?\nAnswer: 1440\n\n"
)


def normalize_qa_answer(s: str) -> str:
    s = s.lower()
    s = re.sub(r"^\s*(?:answer|final answer)\s*[:\-]\s*", "", s)
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def compute_em_and_f1(pred: str, golds: Sequence[str]) -> Tuple[int, float]:
    p_norm = normalize_qa_answer(pred)
    p_toks = p_norm.split()
    best_em = 0
    best_f1 = 0.0
    for g in golds:
        g_norm = normalize_qa_answer(g)
        if not g_norm:
            continue
        if p_norm == g_norm:
            return 1, 1.0
        g_toks = g_norm.split()
        if not p_toks or not g_toks:
            continue
        common = Counter(p_toks) & Counter(g_toks)
        n_same = sum(common.values())
        if n_same == 0:
            continue
        prec = n_same / len(p_toks)
        rec = n_same / len(g_toks)
        f1 = 2.0 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
    return best_em, best_f1


def classify_answer_type(answer: str) -> str:
    an = normalize_qa_answer(answer)
    if an in ("yes", "no"):
        return "yes_no"
    if re.search(r"\d", an):
        return "number_or_date"
    return "entity_or_other"


def norm_title(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def format_passage(title: str, text: str) -> str:
    t = title.strip()
    body = " ".join(text.strip().split())
    return f"{t}: {body}" if t else body


def build_qa_prompt(condition: str, question: str, raw_passages: Optional[Sequence[str]] = None) -> str:
    if condition == "D1":
        prefix = FEWSHOT_D1
    elif condition == "D2a":
        prefix = FEWSHOT_D2A
    else:
        prefix = FEWSHOT_D2B

    if raw_passages:
        ctx = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(raw_passages))
        return f"{prefix}Reference passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    return f"{prefix}Question: {question}\nAnswer:"


def build_bridge_prompt(question: str, passages: Sequence[str], few_shot: bool = True) -> str:
    if few_shot:
        shots = (
            "Extract ONLY the exact intermediate entity name or short answer to the first sub-question needed to answer the multi-hop question. Output nothing else.\n\n"
            "Passages:\n"
            "[1] The Eiffel Tower is a wrought-iron lattice tower located on the Champ de Mars in Paris, France.\n"
            "Question: Who is the mayor of the city where the Eiffel Tower is located?\n"
            "Intermediate entity: Paris\n\n"
            "Passages:\n"
            "[1] Inception is a 2010 science fiction action film written and directed by Christopher Nolan.\n"
            "Question: Where was the director of Inception born?\n"
            "Intermediate entity: Christopher Nolan\n\n"
            "Passages:\n"
            "[1] The Danube flows through Vienna, which is the capital and most populous city of Austria.\n"
            "Question: What currency is used in the country whose capital is Vienna?\n"
            "Intermediate entity: Austria\n\n"
        )
    else:
        shots = (
            "Identify ONLY the exact intermediate entity name or short answer to the first step needed to answer the question, nothing else.\n\n"
        )
    p_str = "\n".join(f"[{k + 1}] {p}" for k, p in enumerate(passages))
    return f"{shots}Passages:\n{p_str}\nQuestion: {question}\nIntermediate entity:"


def build_search_query_prompt(question: str, passages: Sequence[str]) -> str:
    shots = (
        "Given the question and reference passages already retrieved, write ONE short, focused search query "
        "(3-10 words) to find the missing passage needed to answer the question. Output ONLY the search query.\n\n"
        "Passages:\n"
        "[1] Inception: Inception is a 2010 science fiction action film written and directed by Christopher Nolan.\n"
        "Question: What is the nationality of the director of Inception?\n"
        "Search query: Christopher Nolan nationality\n\n"
        "Passages:\n"
        "[1] Alexander Graham Bell: Alexander Graham Bell was a Scottish-born inventor credited with patenting the first practical telephone.\n"
        "Question: What is the capital of the country where the inventor of the telephone was born?\n"
        "Search query: Scotland capital city\n\n"
        "Passages:\n"
        "[1] Titanic (1997 film): Titanic is a 1997 American epic romance and disaster film directed by James Cameron.\n"
        "Question: Who is the spouse of the director of Titanic?\n"
        "Search query: James Cameron spouse wife\n\n"
    )
    p_str = "\n".join(f"[{k + 1}] {p}" for k, p in enumerate(passages))
    return f"{shots}Passages:\n{p_str}\nQuestion: {question}\nSearch query:"


def find_mention_and_sentence(passage: str, mention: str) -> Optional[Tuple[str, str]]:
    m_clean = str(mention or "").strip()
    if len(m_clean) < 2:
        return None
    low_p = passage.lower()
    low_m = m_clean.lower()
    pos = low_p.find(low_m)
    if pos < 0:
        m_noparen = re.sub(r"\s*\([^)]*\)\s*$", "", m_clean).strip()
        if len(m_noparen) >= 3 and m_noparen.lower() != low_m:
            pos = low_p.find(m_noparen.lower())
            if pos >= 0:
                m_clean = m_noparen
    if pos < 0:
        return None

    matched_span = passage[pos : pos + len(m_clean)]
    lines = passage.split("\n")
    offset = 0
    for ln in lines:
        ln_end = offset + len(ln)
        if offset <= pos < ln_end:
            rel = pos - offset
            sents = [s for s in re.split(r"(?<=[.!?])\s+", ln) if s]
            cur = 0
            for s in sents:
                s_idx = ln.find(s, cur)
                if s_idx <= rel < s_idx + len(s):
                    return matched_span, s.strip()
                cur = s_idx + len(s)
            return matched_span, ln.strip()
        offset = ln_end + 1
    return matched_span, passage.strip()


def extract_oracle_additions_multi(
    meta: Sequence[Dict[str, Any]],
    bp: Sequence[str],
    p1_topk: Sequence[Sequence[int]],
) -> Dict[str, Any]:
    mention_in_p1: List[int] = []
    span_added: List[str] = []
    for i, m in enumerate(meta):
        b_ans = str(m.get("bridge_answer", m.get("hop2_title", ""))).strip()
        found_span: Optional[str] = None
        for pid in p1_topk[i]:
            hit = find_mention_and_sentence(bp[int(pid)], b_ans)
            if hit is not None:
                found_span = hit[0]
                break
        if found_span is not None:
            mention_in_p1.append(1)
            span_added.append(found_span)
        else:
            mention_in_p1.append(0)
            span_added.append(bp[int(p1_topk[i][0])])
    return {
        "mention_in_p1": mention_in_p1,
        "mention_in_p1_pct": round(100.0 * float(np.mean(mention_in_p1)), 3),
        "span_added": span_added,
    }


def score_arm_multi(
    meta: Sequence[Dict[str, Any]],
    p1_topk: Sequence[Sequence[int]],
    p2_top2: Sequence[Sequence[int]],
    added_texts: Sequence[str],
    mention_in_p1: Sequence[int],
    save_added_texts: bool = False,
) -> Dict[str, Any]:
    n = len(meta)
    h1_hits, h2_hits, chain_hits, h2_cond, h2_cond_m = [], [], [], [], []
    for i in range(n):
        g1, g2 = int(meta[i]["gold_bank_pair"][0]), int(meta[i]["gold_bank_pair"][1])
        p1 = [int(x) for x in p1_topk[i]]
        p2 = [int(x) for x in p2_top2[i]]
        union_set = set(p1) | set(p2)
        h1 = int(g1 in p1)
        h2 = int(g2 in p2)
        ch = int((g1 in union_set) and (g2 in union_set))
        h1_hits.append(h1)
        h2_hits.append(h2)
        chain_hits.append(ch)
        if h1:
            h2_cond.append(int(g2 in union_set))
            if mention_in_p1[i]:
                h2_cond_m.append(int(g2 in union_set))
    out: Dict[str, Any] = {
        "n": n,
        "hop1_pct": round(100.0 * float(np.mean(h1_hits)), 3),
        "hop2_cond_pct": round(100.0 * float(np.mean(h2_cond)), 3) if h2_cond else 0.0,
        "hop2_cond_mention_pct": round(100.0 * float(np.mean(h2_cond_m)), 3) if h2_cond_m else 0.0,
        "chain_full_pct": round(100.0 * float(np.mean(chain_hits)), 3),
        "hop1_hits": h1_hits,
        "hop2_hits": h2_hits,
        "chain_hits": chain_hits,
        "sample_added": list(added_texts[:10]),
    }
    if save_added_texts:
        out["added_texts"] = list(added_texts)
    return out


def score_title_chain_hits(
    meta: Sequence[Dict[str, Any]],
    p_norm_titles: Sequence[str],
    p1_k: Sequence[Sequence[int]],
    p2_k: Sequence[Sequence[int]],
) -> Tuple[float, List[int]]:
    hits = []
    for i, m in enumerate(meta):
        t1 = norm_title(m["hop1_title"])
        t2 = norm_title(m["hop2_title"])
        u_titles = {p_norm_titles[int(pid)] for pid in (list(p1_k[i]) + list(p2_k[i]))}
        hits.append(int((t1 in u_titles) and (t2 in u_titles)))
    return round(100.0 * float(np.mean(hits)), 3), hits
