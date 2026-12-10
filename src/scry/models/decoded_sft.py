from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from scry.data.bm25 import STOPWORDS, FastSparseBM25, bm25_tokenize, score_pool_bm25
from scry.eval.answerer import get_chat_parts
from scry.eval.metrics import select_topk_indices
from scry.models.tail_attention import ensure_qwen35_cpu_fallback
from scry.models.tokens import extract_candidate_text

YES_TEXT_VARIANTS: Tuple[str, ...] = (" yes", "yes", " Yes", "Yes")
NO_TEXT_VARIANTS: Tuple[str, ...] = (" no", "no", " No", "No")

SYSTEM_INSTRUCTION = (
    "You are a multi-hop retrieval controller. Given the question and numbered candidate passages, "
    "output ONLY the three lines below in exact format:\n"
    "Selected: [i1, i2, ...]\n"
    "Sufficient: yes|no\n"
    "Bridge: <comma-separated bridge entities or none>"
)


def _is_offline_env() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in ("1", "true", "True")
    )


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


@dataclass
class DecodedSFTConfig:
    model_id: str = "Qwen/Qwen3.5-0.8B"
    max_cand_tokens: int = 256
    max_query_tokens: int = 128
    max_new_tokens: int = 48
    attn_implementation: str = "sdpa"
    min_dynamic_k: int = 2
    max_dynamic_k: int = 4


def _truncate_text_to_tokens(tok: Any, text: str, max_tokens: int) -> str:
    s = str(text or "")
    if max_tokens <= 0:
        return ""
    ids = tok.encode(s, add_special_tokens=False)
    if len(ids) <= int(max_tokens):
        return s
    if hasattr(tok, "decode"):
        return str(tok.decode(ids[: int(max_tokens)], skip_special_tokens=True))
    return " ".join(s.split()[: int(max_tokens)])


def get_decoded_sft_stop_ids(tok: Any) -> Set[int]:
    # Stop only on true EOS/EOT tokens; newline must not terminate the 3-line target.
    sids: Set[int] = set()
    eos_id = getattr(tok, "eos_token_id", None)
    if eos_id is not None:
        if isinstance(eos_id, (list, tuple)):
            sids.update(int(x) for x in eos_id if x is not None and int(x) >= 0)
        elif int(eos_id) >= 0:
            sids.add(int(eos_id))
    unk_id = getattr(tok, "unk_token_id", None)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if callable(conv):
        for special in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>", "</s>"):
            try:
                tid = conv(special)
            except Exception:
                tid = None
            if tid is not None and tid != unk_id and int(tid) >= 0:
                sids.add(int(tid))
    return sids


def get_primary_eos_id(tok: Any) -> int:
    eos_id = getattr(tok, "eos_token_id", None)
    if isinstance(eos_id, (list, tuple)) and eos_id:
        return int(eos_id[0])
    if eos_id is not None:
        return int(eos_id)
    conv = getattr(tok, "convert_tokens_to_ids", None)
    if callable(conv):
        for special in ("<|im_end|>", "<|endoftext|>", "</s>"):
            tid = conv(special)
            if tid is not None and int(tid) >= 0:
                return int(tid)
    return 0


def get_yes_no_bpe_token_ids(tok: Any) -> Tuple[List[int], List[int]]:
    yes_ids: List[int] = []
    no_ids: List[int] = []
    seen_y: Set[int] = set()
    seen_n: Set[int] = set()

    for s in YES_TEXT_VARIANTS:
        ids = [int(x) for x in tok.encode(s, add_special_tokens=False)]
        if len(ids) == 1 and ids[0] not in seen_y:
            seen_y.add(ids[0])
            yes_ids.append(ids[0])

    for s in NO_TEXT_VARIANTS:
        ids = [int(x) for x in tok.encode(s, add_special_tokens=False)]
        if len(ids) == 1 and ids[0] not in seen_n:
            seen_n.add(ids[0])
            no_ids.append(ids[0])

    return yes_ids, no_ids


def get_chat_headers_safe(tok: Any, model_id: str) -> Tuple[str, str]:
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        user_hdr, asst_hdr, _ = get_chat_parts(tok, model_id)
        return user_hdr, asst_hdr
    return "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"


def format_decoded_sft_prompt(
    tok: Any,
    question: str,
    candidates: Sequence[Any],
    model_id: str = "Qwen/Qwen3.5-0.8B",
    max_cand_tokens: int = 256,
    max_query_tokens: int = 128,
    user_hdr: Optional[str] = None,
    asst_hdr: Optional[str] = None,
) -> str:
    if user_hdr is None or asst_hdr is None:
        u_h, a_h = get_chat_headers_safe(tok, model_id)
        user_hdr = u_h if user_hdr is None else user_hdr
        asst_hdr = a_h if asst_hdr is None else asst_hdr

    q_trunc = _truncate_text_to_tokens(tok, str(question), max_tokens=int(max_query_tokens)).strip()
    cand_lines: List[str] = []
    for idx, cand in enumerate(candidates, start=1):
        c_raw = extract_candidate_text(cand)
        c_trunc = _truncate_text_to_tokens(tok, c_raw, max_tokens=int(max_cand_tokens)).strip()
        cand_lines.append(f"[{idx}] {c_trunc}")

    body = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Question: {q_trunc}\n\n"
        + "\n".join(cand_lines)
        + f"\n\nQuestion: {q_trunc}"
    )
    return f"{user_hdr}{body}{asst_hdr}"


def extract_grounded_bridge_answers(
    item: Dict[str, Any],
    present_cand_texts: Sequence[str],
    k_count: int,
) -> List[str]:
    all_cand_lower = "\n".join(str(t) for t in present_cand_texts).lower()
    raw_spans = list(item.get("bridge_spans") or [])
    indexed_spans = sorted(
        enumerate(raw_spans),
        key=lambda pair: (int(pair[1].get("hop_idx", 0)), pair[0]),
    )

    grounded: List[str] = []
    seen_lower: Set[str] = set()
    for _, bspan in indexed_spans:
        orig_c = int(bspan.get("cand_idx", -1))
        if not (0 <= orig_c < int(k_count)):
            continue
        ans = str(bspan.get("answer", "") or "").strip()
        if ans:
            ans_low = ans.lower()
            if ans_low in all_cand_lower and ans_low not in seen_lower:
                seen_lower.add(ans_low)
                grounded.append(ans)
        else:
            for t in bspan.get("target_terms") or []:
                ts = str(t or "").strip()
                if not ts:
                    continue
                ts_low = ts.lower()
                if ts_low in all_cand_lower and ts_low not in seen_lower:
                    seen_lower.add(ts_low)
                    grounded.append(ts)
    return grounded


def build_decoded_sft_training_example(
    tok: Any,
    item: Dict[str, Any],
    rng: Optional[random.Random] = None,
    permute: bool = True,
    model_id: str = "Qwen/Qwen3.5-0.8B",
    max_cand_tokens: int = 256,
    max_query_tokens: int = 128,
    user_hdr: Optional[str] = None,
    asst_hdr: Optional[str] = None,
) -> Dict[str, Any]:
    candidates = list(item["candidates"])
    k_count = len(candidates)

    perm = list(range(k_count))
    if permute and k_count > 1:
        if rng is not None:
            rng.shuffle(perm)
        else:
            random.shuffle(perm)

    inv_perm = [0] * k_count
    for new_i, orig_i in enumerate(perm):
        inv_perm[orig_i] = new_i

    perm_cands = [candidates[orig_i] for orig_i in perm]
    perm_texts = [extract_candidate_text(c) for c in perm_cands]

    prompt_str = format_decoded_sft_prompt(
        tok=tok,
        question=str(item["question"]),
        candidates=perm_texts,
        model_id=model_id,
        max_cand_tokens=max_cand_tokens,
        max_query_tokens=max_query_tokens,
        user_hdr=user_hdr,
        asst_hdr=asst_hdr,
    )

    raw_hop_order = [int(i) for i in (item.get("gold_hop_order") or []) if 0 <= int(i) < k_count]
    raw_gold = sorted({int(i) for i in (item.get("gold_indices") or []) if 0 <= int(i) < k_count})
    ordered_orig = raw_hop_order if raw_hop_order else raw_gold

    sel_1idx: List[int] = []
    seen_sel: Set[int] = set()
    for orig_i in ordered_orig:
        idx1 = inv_perm[orig_i] + 1
        if idx1 not in seen_sel:
            seen_sel.add(idx1)
            sel_1idx.append(idx1)
    if not raw_gold:
        sel_1idx = []

    is_suff = int(item.get("sufficient", 1)) == 1
    suff_str = "yes" if is_suff else "no"

    grounded_bridges = extract_grounded_bridge_answers(
        item=item, present_cand_texts=perm_texts, k_count=k_count
    )
    bridge_str = ", ".join(grounded_bridges) if grounded_bridges else "none"

    target_str = (
        f"Selected: [{', '.join(str(x) for x in sel_1idx)}]\n"
        f"Sufficient: {suff_str}\n"
        f"Bridge: {bridge_str}"
    )

    prompt_ids = [int(x) for x in tok.encode(prompt_str, add_special_tokens=False)]
    target_ids = [int(x) for x in tok.encode(target_str, add_special_tokens=False)]
    eos_id = get_primary_eos_id(tok)
    target_ids_with_eos = target_ids + [eos_id]

    input_ids = prompt_ids + target_ids_with_eos
    labels = ([-100] * len(prompt_ids)) + target_ids_with_eos

    return {
        "input_ids": input_ids,
        "labels": labels,
        "prompt_len": len(prompt_ids),
        "target_len": len(target_ids_with_eos),
        "perm": perm,
        "inv_perm": inv_perm,
        "prompt_text": prompt_str,
        "target_text": target_str,
        "selected_1idx": sel_1idx,
        "sufficient": int(is_suff),
        "grounded_bridges": grounded_bridges,
    }


def extract_bridge_terms_from_text(bridge_text: str, k_max: int = 8) -> List[Tuple[str, float]]:
    cleaned = str(bridge_text or "").strip()
    if not cleaned or cleaned.lower() == "none":
        return []
    raw_toks = bm25_tokenize(cleaned)
    ws: List[str] = []
    seen: Set[str] = set()
    for w in raw_toks:
        wl = w.lower()
        if wl == "none" or wl in STOPWORDS or wl in seen:
            continue
        seen.add(wl)
        ws.append(wl)
        if len(ws) >= int(k_max):
            break
    if not ws:
        return []
    weight = 1.0 / float(len(ws))
    return [(w, weight) for w in ws]


def parse_decoded_sft_output(
    decoded_text: str,
    question: str,
    candidates: Sequence[str],
    min_dynamic_k: int = 2,
    max_dynamic_k: int = 4,
) -> Dict[str, Any]:
    k_count = len(candidates)
    text = str(decoded_text or "")

    m_sel = re.search(r"(?im)^\s*Selected\s*:\s*([^\r\n]*)", text)
    decoded_selected: List[int] = []
    seen_sel: Set[int] = set()
    if m_sel is not None:
        sel_rhs = m_sel.group(1)
        for num_s in re.findall(r"\d+", sel_rhs):
            idx0 = int(num_s) - 1
            if 0 <= idx0 < k_count and idx0 not in seen_sel:
                seen_sel.add(idx0)
                decoded_selected.append(idx0)

    m_suff = re.search(r"(?im)^\s*Sufficient\s*:\s*(yes|no)\b", text)
    decoded_sufficient: Optional[int] = None
    if m_suff is not None:
        decoded_sufficient = 1 if m_suff.group(1).lower() == "yes" else 0

    m_br = re.search(r"(?im)^\s*Bridge\s*:\s*([^\r\n]*)", text)
    bridge_raw = m_br.group(1).strip() if m_br is not None else ""
    bridge_terms = extract_bridge_terms_from_text(bridge_raw, k_max=8)

    parse_valid = bool(m_sel is not None and m_suff is not None and m_br is not None)

    bm_scores = score_pool_bm25(question, candidates)
    bm_order = select_topk_indices(bm_scores, k=k_count)
    full_order = list(decoded_selected) + [i for i in bm_order if i not in seen_sel]
    scores = [0.0] * k_count
    for rank_pos, cid in enumerate(full_order):
        scores[cid] = float(k_count - rank_pos)

    sel_dyn = list(decoded_selected[: max(1, int(max_dynamic_k))])
    if len(sel_dyn) < min(int(min_dynamic_k), k_count):
        sel_set = set(sel_dyn)
        for cid in bm_order:
            if cid not in sel_set:
                sel_dyn.append(cid)
                sel_set.add(cid)
                if len(sel_dyn) >= min(int(min_dynamic_k), k_count):
                    break

    return {
        "parse_valid": parse_valid,
        "decoded_selected": decoded_selected,
        "selected_dynamic": sel_dyn,
        "decoded_sufficient": decoded_sufficient,
        "bridge_raw": bridge_raw,
        "bridge_terms": bridge_terms,
        "scores": scores,
    }


def compute_bpe_yes_no_prob(
    logits_1d: torch.Tensor,
    yes_ids: Sequence[int],
    no_ids: Sequence[int],
) -> float:
    probs = F.softmax(logits_1d.detach().float(), dim=-1)
    vocab_n = int(probs.shape[-1])
    y_valid = [int(i) for i in yes_ids if 0 <= int(i) < vocab_n]
    n_valid = [int(i) for i in no_ids if 0 <= int(i) < vocab_n]
    p_yes = float(probs[y_valid].sum().item()) if y_valid else 0.0
    p_no = float(probs[n_valid].sum().item()) if n_valid else 0.0
    denom = p_yes + p_no
    if denom <= 1e-12:
        return 0.5
    return float(p_yes / denom)


class DecodedSFTPredictor:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        config: DecodedSFTConfig,
        device: Optional[torch.device | str] = None,
        compile_decode: bool = False,
        name: str = "decoded_sft_0_8b_seed42",
    ) -> None:
        ensure_qwen35_cpu_fallback()
        self.model = model
        self.tok = tokenizer
        self.config = config
        self.device = (
            torch.device(device)
            if device is not None
            else next(model.parameters()).device
        )
        self.compile_decode = bool(compile_decode)
        self.name = str(name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.user_hdr, self.asst_hdr = get_chat_headers_safe(self.tok, config.model_id)
        self.stop_ids = get_decoded_sft_stop_ids(self.tok)
        self.yes_ids, self.no_ids = get_yes_no_bpe_token_ids(self.tok)

        self._step_fn: Any = self.model
        if self.compile_decode:
            self._step_fn = torch.compile(self.model, mode="default", dynamic=True)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: str | Path,
        device: Optional[torch.device | str] = None,
        dtype: torch.dtype = torch.bfloat16,
        compile_decode: bool = False,
        name: Optional[str] = None,
        local_files_only: bool = True,
    ) -> "DecodedSFTPredictor":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cdir = Path(ckpt_dir)
        cfg_path = cdir / "decoded_sft_config.json"
        if cfg_path.is_file():
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            raw.pop("extra_meta", None)
            cfg = DecodedSFTConfig(**raw)
        else:
            cfg = DecodedSFTConfig()

        tok_dir = cdir / "tokenizer"
        tok_src = str(tok_dir) if tok_dir.is_dir() else cfg.model_id
        tok = AutoTokenizer.from_pretrained(
            tok_src, trust_remote_code=True, local_files_only=local_files_only
        )
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        model_dir = cdir / "model" if (cdir / "model").is_dir() else cdir
        dev = torch.device(device) if device is not None else torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        lm = (
            AutoModelForCausalLM.from_pretrained(
                str(model_dir),
                dtype=dtype,
                attn_implementation=cfg.attn_implementation,
                trust_remote_code=True,
                local_files_only=True,
            )
            .to(dev)
            .eval()
        )
        arm_name = name or (
            f"decoded_sft_0_8b_{'compiled' if compile_decode else 'eager'}"
        )
        return cls(
            model=lm,
            tokenizer=tok,
            config=cfg,
            device=dev,
            compile_decode=compile_decode,
            name=arm_name,
        )

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        del bm25
        cand_texts = [extract_candidate_text(c) for c in candidates]
        _sync_cuda(self.device)
        t0 = time.perf_counter()

        prompt = format_decoded_sft_prompt(
            tok=self.tok,
            question=str(question),
            candidates=cand_texts,
            model_id=self.config.model_id,
            max_cand_tokens=self.config.max_cand_tokens,
            max_query_tokens=self.config.max_query_tokens,
            user_hdr=self.user_hdr,
            asst_hdr=self.asst_hdr,
        )
        ids = [int(x) for x in self.tok.encode(prompt, add_special_tokens=False)]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)

        out = self.model(input_ids=inp, use_cache=True, logits_to_keep=1, return_dict=True)
        cache = getattr(out, "cache", None) or out.past_key_values
        cur_logits = out.logits[0, -1]
        nxt = int(torch.argmax(cur_logits, dim=-1).item())

        gen: List[int] = []
        pos = len(ids)
        p_suff_bpe: Optional[float] = None
        suff_captured = False

        for _ in range(int(self.config.max_new_tokens)):
            if nxt in self.stop_ids:
                break

            # Capture BPE yes/no probability at the first non-whitespace token after "Sufficient:".
            if not suff_captured and gen:
                so_far = self.tok.decode(gen, skip_special_tokens=True)
                if "Sufficient:" in so_far:
                    after_colon = so_far.split("Sufficient:", 1)[1]
                    if after_colon.strip() == "":
                        nxt_piece = self.tok.decode([nxt], skip_special_tokens=True)
                        if nxt_piece.strip() != "":
                            p_suff_bpe = compute_bpe_yes_no_prob(
                                cur_logits, self.yes_ids, self.no_ids
                            )
                            suff_captured = True

            gen.append(nxt)
            step_out = self._step_fn(
                input_ids=torch.tensor([[nxt]], dtype=torch.long, device=self.device),
                cache=cache,
                cache_position=torch.tensor([pos], dtype=torch.long, device=self.device),
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = getattr(step_out, "cache", None) or step_out.past_key_values
            cur_logits = step_out.logits[0, -1]
            nxt = int(torch.argmax(cur_logits, dim=-1).item())
            pos += 1

        decoded = self.tok.decode(gen, skip_special_tokens=True).strip()
        parsed = parse_decoded_sft_output(
            decoded_text=decoded,
            question=str(question),
            candidates=cand_texts,
            min_dynamic_k=self.config.min_dynamic_k,
            max_dynamic_k=self.config.max_dynamic_k,
        )

        if p_suff_bpe is not None:
            p_suff = float(p_suff_bpe)
        elif parsed["decoded_sufficient"] is not None:
            p_suff = float(parsed["decoded_sufficient"])
        else:
            p_suff = 0.5

        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)

        return {
            "scores": parsed["scores"],
            "probs": None,
            "decoded_selected": parsed["decoded_selected"],
            "selected_dynamic": parsed["selected_dynamic"],
            "decoded_sufficient": parsed["decoded_sufficient"],
            "p_sufficient": p_suff,
            "p_sufficient_from_bpe": bool(p_suff_bpe is not None),
            "stop_search": bool(parsed["decoded_sufficient"] == 1),
            "parse_valid": bool(parsed["parse_valid"]),
            "bridge_terms": parsed["bridge_terms"],
            "bridge_raw": parsed["bridge_raw"],
            "spans": [],
            "decoded_text": decoded,
            "decoded_tokens": len(gen),
            "gen_tokens": len(gen),
            "latency_ms": float(ms),
        }
