from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from scry.eval.metrics import compute_em_and_f1

FEWSHOT_D2B = (
    "Answer the multi-hop question with ONLY the exact short answer (entity name, date, or number), nothing else.\n\n"
    "Question: What is the capital of the country where the inventor of the telephone was born?\nAnswer: Edinburgh\n\n"
    "Question: Who is the spouse of the director of Titanic?\nAnswer: Suzy Amis\n\n"
    "Question: In what year was the university attended by the author of 1984 founded?\nAnswer: 1440\n\n"
)

_PROMPT_MEMO: Dict[Tuple[int, str, int, int, str], Tuple[str, int, int, float]] = {}


def clear_prompt_memo() -> None:
    _PROMPT_MEMO.clear()


def is_offline_mode() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in ("1", "true", "True")
    )


def build_qa_prompt(question: str, raw_passages: Optional[Sequence[str]] = None) -> str:
    if raw_passages:
        ctx = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(raw_passages))
        return f"{FEWSHOT_D2B}Reference passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    return f"{FEWSHOT_D2B}Question: {question}\nAnswer:"


def get_chat_parts(tok: Any, model_id: str) -> Tuple[str, str, Dict[str, Any]]:
    extra: Dict[str, Any] = {"enable_thinking": False} if "qwen" in model_id.lower() else {}
    try:
        ch = tok.apply_chat_template(
            [{"role": "user", "content": "X"}],
            tokenize=False,
            add_generation_prompt=True,
            **extra,
        )
    except TypeError:
        extra = {}
        ch = tok.apply_chat_template(
            [{"role": "user", "content": "X"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    user_hdr, asst_hdr = ch.split("X", 1)
    # Qwen4-35B-A3B emits prose after <think></think> unless anchored with an "Answer:" prefill.
    if "qwen4" in model_id.lower():
        asst_hdr = f"{asst_hdr}Answer:"
    return user_hdr, asst_hdr, extra


def get_stop_ids(tok: Any) -> set[int]:
    sids: set[int] = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, (list, tuple)):
            sids.update(int(x) for x in tok.eos_token_id)
        else:
            sids.add(int(tok.eos_token_id))
    for special in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "</s>"):
        tid = tok.convert_tokens_to_ids(special)
        if tid is not None and tid != tok.unk_token_id and int(tid) >= 0:
            sids.add(int(tid))
    # Encode "a\n" rather than bare "\n" so SentencePiece tokenizers don't return a leading-space token.
    nl_ids = tok.encode("a\n", add_special_tokens=False)
    a_ids = tok.encode("a", add_special_tokens=False)
    if nl_ids and (not a_ids or nl_ids[-1] != a_ids[-1]):
        sids.add(int(nl_ids[-1]))
    return sids


def load_frozen_answerer(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: Optional[bool] = None,
) -> Tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    clear_prompt_memo()
    offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, local_files_only=offline)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=dtype,
            trust_remote_code=True,
            local_files_only=offline,
        )
        .to(device)
        .eval()
    )
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _batch_tokenize_exact(tok: Any, texts: Sequence[str], chunk_size: int = 2048) -> List[List[int]]:
    out: List[List[int]] = []
    for st in range(0, len(texts), chunk_size):
        chunk = list(texts[st : st + chunk_size])
        out.extend(tok(chunk, add_special_tokens=False)["input_ids"])
    return out


@torch.inference_mode()
def batched_greedy_decode(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    model_id: str,
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 20,
    max_prompt_len: int = 6144,
    return_latencies: bool = False,
) -> Any:
    n = len(prompts)
    preds = [""] * n
    p_toks = [0] * n
    g_toks = [1] * n
    item_ms_list = [0.0] * n
    if n == 0:
        return (preds, p_toks, g_toks, item_ms_list) if return_latencies else (preds, p_toks, g_toks)

    mid_key = str(model_id)
    m_id = id(model)
    max_new = int(max_new_tokens)
    max_plen = int(max_prompt_len)
    bs_cap = max(1, int(batch_size))

    uncached_prompt_to_indices: Dict[str, List[int]] = {}
    for idx, p in enumerate(prompts):
        p_str = str(p)
        mkey = (m_id, mid_key, max_new, max_plen, p_str)
        cached = _PROMPT_MEMO.get(mkey)
        if cached is not None:
            preds[idx], p_toks[idx], g_toks[idx], item_ms_list[idx] = cached
        else:
            uncached_prompt_to_indices.setdefault(p_str, []).append(idx)

    if not uncached_prompt_to_indices:
        return (preds, p_toks, g_toks, item_ms_list) if return_latencies else (preds, p_toks, g_toks)

    user_hdr, asst_hdr, _ = get_chat_parts(tok, model_id)
    stop_ids = get_stop_ids(tok)
    pad_id = (
        tok.pad_token_id
        if tok.pad_token_id is not None
        else (
            int(tok.eos_token_id)
            if not isinstance(tok.eos_token_id, list)
            else int(tok.eos_token_id[0])
        )
    )

    uniq_prompts = list(uncached_prompt_to_indices.keys())
    full_texts = [f"{user_hdr}{p}{asst_hdr}" for p in uniq_prompts]
    raw_id_lists = _batch_tokenize_exact(tok, full_texts)

    entries: List[Tuple[int, int, str, List[int]]] = []
    for pos, (p_str, il) in enumerate(zip(uniq_prompts, raw_id_lists)):
        if len(il) > max_plen:
            il = il[-max_plen:]
        entries.append((len(il), pos, p_str, il))
    entries.sort(key=lambda x: (x[0], x[1]))

    is_large_moe = ("qwen4" in mid_key.lower()) or ("35b" in mid_key.lower())
    long_bs_cap = 1 if is_large_moe else min(bs_cap, 4)
    batches: List[List[Tuple[int, int, str, List[int]]]] = []
    i = 0
    total_u = len(entries)
    while i < total_u:
        cur_len = entries[i][0]
        if cur_len > 2048:
            b_list = [entries[i]]
            i += 1
            while i < total_u and len(b_list) < long_bs_cap and entries[i][0] == cur_len:
                b_list.append(entries[i])
                i += 1
            batches.append(b_list)
        else:
            b_list = []
            while i < total_u and len(b_list) < bs_cap and entries[i][0] <= 2048:
                b_list.append(entries[i])
                i += 1
            batches.append(b_list)

    is_cuda = isinstance(device, torch.device) and device.type == "cuda" and torch.cuda.is_available()
    for batch in batches:
        bsz = len(batch)
        id_lists = [e[3] for e in batch]
        min_q = min(len(x) for x in id_lists)
        max_q = max(len(x) for x in id_lists)
        use_no_mask = (min_q == max_q)
        cpos = torch.arange(0, max_q, dtype=torch.long, device=device)

        if is_cuda:
            torch.cuda.synchronize(device)
        t_batch0 = time.perf_counter()

        if use_no_mask:
            q_ids = torch.tensor(id_lists, dtype=torch.long, device=device)
            q_pos = cpos.unsqueeze(0).expand(bsz, max_q).contiguous()
            last_pos = torch.full((bsz,), max_q - 1, dtype=torch.long, device=device)
            cur_mask: Optional[torch.Tensor] = None
            out = model(
                input_ids=q_ids,
                attention_mask=None,
                cache_position=cpos,
                position_ids=q_pos,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
        else:
            q_ids = torch.full((bsz, max_q), pad_id, dtype=torch.long, device=device)
            q_mask = torch.zeros((bsz, max_q), dtype=torch.long, device=device)
            for b, x in enumerate(id_lists):
                q_ids[b, max_q - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
                q_mask[b, max_q - len(x) :] = 1
            q_pos = (q_mask.long().cumsum(-1) - 1).clamp(min=0)
            last_pos = q_pos[:, -1]
            cur_mask = q_mask
            out = model(
                input_ids=q_ids,
                attention_mask=q_mask,
                cache_position=cpos,
                position_ids=q_pos,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )

        cache = getattr(out, "cache", None) or out.past_key_values
        nxt = torch.argmax(out.logits[:, -1, :], dim=-1).to(device)
        gen: List[List[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        cur_cpos = max_q

        for _ in range(max_new):
            nxt_list = nxt.tolist()
            all_done = True
            for b in range(bsz):
                if not finished[b]:
                    if nxt_list[b] in stop_ids:
                        finished[b] = True
                    else:
                        gen[b].append(int(nxt_list[b]))
                        all_done = False
            if all_done:
                break
            last_pos = last_pos + 1
            if not use_no_mask:
                assert cur_mask is not None
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1)
            out = model(
                input_ids=nxt.unsqueeze(1),
                attention_mask=None if use_no_mask else cur_mask,
                cache=cache,
                cache_position=torch.tensor([cur_cpos], dtype=torch.long, device=device),
                position_ids=last_pos.unsqueeze(1),
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = getattr(out, "cache", None) or out.past_key_values
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1).to(device)
            cur_cpos += 1

        if is_cuda:
            torch.cuda.synchronize(device)
        per_item_ms = 1000.0 * (time.perf_counter() - t_batch0) / max(1, bsz)

        for b, (tok_len, _, p_str, _) in enumerate(batch):
            txt = tok.decode(gen[b], skip_special_tokens=True).strip()
            pred_str = txt.split("\n")[0].strip() if txt else ""
            gt = max(1, len(gen[b]))
            mkey = (m_id, mid_key, max_new, max_plen, p_str)
            _PROMPT_MEMO[mkey] = (pred_str, int(tok_len), int(gt), float(per_item_ms))
            for orig_idx in uncached_prompt_to_indices[p_str]:
                preds[orig_idx] = pred_str
                p_toks[orig_idx] = int(tok_len)
                g_toks[orig_idx] = int(gt)
                item_ms_list[orig_idx] = float(per_item_ms)

    return (preds, p_toks, g_toks, item_ms_list) if return_latencies else (preds, p_toks, g_toks)


@torch.inference_mode()
def evaluate_answerer_on_selections(
    model: Any,
    tok: Any,
    model_id: str,
    questions: Sequence[str],
    aliases_list: Sequence[Sequence[str]],
    selected_passages_list: Sequence[Sequence[str]],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 20,
    max_prompt_len: int = 6144,
) -> List[Dict[str, Any]]:
    prompts = [build_qa_prompt(q, ps) for q, ps in zip(questions, selected_passages_list)]
    preds, p_toks, g_toks, item_ms_list = batched_greedy_decode(
        model=model,
        tok=tok,
        prompts=prompts,
        model_id=model_id,
        device=device,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        max_prompt_len=max_prompt_len,
        return_latencies=True,
    )
    out: List[Dict[str, Any]] = []
    for pred, aliases, pt, gt, ims in zip(preds, aliases_list, p_toks, g_toks, item_ms_list):
        em, f1 = compute_em_and_f1(pred, aliases)
        out.append(
            {
                "pred_ans": pred,
                "em_hit": int(em),
                "f1": float(f1),
                "prompt_toks": int(pt),
                "gen_toks": int(gt),
                "answerer_ms": round(float(ims), 3),
            }
        )
    return out
