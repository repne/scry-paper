from __future__ import annotations

import copy
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F


def _clone_val(v: Any) -> Any:
    if torch.is_tensor(v):
        return v.clone()
    if isinstance(v, dict):
        return {k: (t.clone() if torch.is_tensor(t) else copy.deepcopy(t)) for k, t in v.items()}
    return copy.deepcopy(v)


def snapshot_hybrid_cache(cache: Any) -> List[Dict[str, Any]]:
    # Deep-copy both FullAttn KV tensors and GDN conv1d/recurrent states for branch-and-restore.
    snap: List[Dict[str, Any]] = []
    for lay in cache.layers:
        snap.append({k: _clone_val(v) for k, v in lay.__dict__.items()})
    return snap


def restore_hybrid_cache(cache: Any, snap: List[Dict[str, Any]]) -> None:
    for lay, state in zip(cache.layers, snap):
        for k, v in state.items():
            setattr(lay, k, _clone_val(v))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_embed = (q * cos_u) + (_rotate_half(q) * sin_u)
    k_embed = (k * cos_u) + (_rotate_half(k) * sin_u)
    return q_embed, k_embed


def repeat_kv_generic(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    bsz, n_kv, slen, hd = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(bsz, n_kv, n_rep, slen, hd)
        .reshape(bsz, n_kv * n_rep, slen, hd)
    )


def get_chat_parts(tok: Any, model_id: str) -> Tuple[str, str, Dict[str, Any]]:
    # Disable default <think> prefill on Qwen3.5 so prompts measure zero-CoT reading/answering.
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
    return user_hdr, asst_hdr, extra


def get_stop_ids(tok: Any) -> set[int]:
    sids: set[int] = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, (list, tuple)):
            sids.update(int(x) for x in tok.eos_token_id)
        else:
            sids.add(int(tok.eos_token_id))
    for special in ("<|eot_id|>", "<|end_of_text|>", "</s>"):
        tid = tok.convert_tokens_to_ids(special)
        if tid is not None and tid != tok.unk_token_id and int(tid) >= 0:
            sids.add(int(tid))
    nl_ids = tok.encode("a\n", add_special_tokens=False)
    a_ids = tok.encode("a", add_special_tokens=False)
    if nl_ids and (not a_ids or nl_ids[-1] != a_ids[-1]):
        sids.add(int(nl_ids[-1]))
    return sids


@torch.inference_mode()
def greedy_decode_bs1_cached(
    model: Any,
    tok: Any,
    logits_last: torch.Tensor,
    cache: Any,
    cur_pos: int,
    stop_ids: set[int],
    device: torch.device,
    max_new: int = 20,
) -> Tuple[str, int]:
    nxt = int(torch.argmax(logits_last, dim=-1).item())
    gen: List[int] = []
    pos = int(cur_pos)
    for _ in range(max_new):
        if nxt in stop_ids:
            break
        gen.append(nxt)
        o = model(
            input_ids=torch.tensor([[nxt]], dtype=torch.long, device=device),
            cache=cache,
            cache_position=torch.tensor([pos], dtype=torch.long, device=device),
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        )
        cache = getattr(o, "cache", None) or o.past_key_values
        nxt = int(torch.argmax(o.logits[0, -1], dim=-1).item())
        pos += 1
    return tok.decode(gen, skip_special_tokens=True).strip(), max(1, len(gen))


@torch.inference_mode()
def batched_greedy_decode_generic(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    model_id: str,
    device: torch.device,
    batch_size: int = 24,
    max_new_tokens: int = 20,
    max_prompt_len: int = 2048,
) -> Tuple[List[str], List[int], List[int]]:
    n = len(prompts)
    preds = [""] * n
    p_toks = [0] * n
    g_toks = [1] * n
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

    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        bsz = ed - st
        id_lists: List[List[int]] = []
        for idx in range(st, ed):
            il = tok.encode(f"{user_hdr}{prompts[idx]}{asst_hdr}", add_special_tokens=False)
            if len(il) > max_prompt_len:
                il = il[-max_prompt_len:]
            id_lists.append(il)
            p_toks[idx] = len(il)

        max_q = max(len(x) for x in id_lists)
        q_ids = torch.full((bsz, max_q), pad_id, dtype=torch.long, device=device)
        q_mask = torch.zeros((bsz, max_q), dtype=torch.long, device=device)
        for b, x in enumerate(id_lists):
            q_ids[b, max_q - len(x) :] = torch.tensor(x, dtype=torch.long, device=device)
            q_mask[b, max_q - len(x) :] = 1
        q_pos = (q_mask.long().cumsum(-1) - 1).clamp(min=0)
        last_pos = q_pos[:, -1]
        cpos = torch.arange(0, max_q, device=device)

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
        nxt = torch.argmax(out.logits[:, -1, :], dim=-1)
        gen: List[List[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        cur_mask = q_mask
        cur_cpos = max_q

        for _ in range(max_new_tokens):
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
            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=device)], dim=1)
            out = model(
                input_ids=nxt.unsqueeze(1),
                attention_mask=cur_mask,
                cache=cache,
                cache_position=torch.tensor([cur_cpos], dtype=torch.long, device=device),
                position_ids=last_pos.unsqueeze(1),
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = getattr(out, "cache", None) or out.past_key_values
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1)
            cur_cpos += 1

        for b in range(bsz):
            txt = tok.decode(gen[b], skip_special_tokens=True).strip()
            preds[st + b] = txt.split("\n")[0].strip() if txt else ""
            g_toks[st + b] = max(1, len(gen[b]))

    return preds, p_toks, g_toks


@torch.inference_mode()
def batched_greedy_decode_with_margin(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    model_id: str,
    device: torch.device,
    batch_size: int = 24,
    max_new_tokens: int = 20,
) -> Tuple[List[str], List[int], List[int], List[float], List[float]]:
    user_hdr, asst_hdr, _ = get_chat_parts(tok, model_id)
    stop_ids = get_stop_ids(tok)
    old_pad_side = tok.padding_side
    tok.padding_side = "left"

    out_texts: List[str] = []
    out_ptoks: List[int] = []
    out_gtoks: List[int] = []
    out_min_margin: List[float] = []
    out_first_ent: List[float] = []

    full_prompts = [f"{user_hdr}{p}{asst_hdr}" for p in prompts]
    for s in range(0, len(full_prompts), batch_size):
        chunk = full_prompts[s : s + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=False)
        inp = enc["input_ids"].to(device)
        amask = enc["attention_mask"].to(device)
        pt_list = amask.sum(dim=1).tolist()
        bsz = inp.shape[0]

        gen_out = model.generate(
            input_ids=inp,
            attention_mask=amask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=list(stop_ids),
        )
        seqs = gen_out.sequences[:, inp.shape[1] :]
        scores = gen_out.scores
        t_gen = len(scores)

        step_margins = []
        first_ents = [0.0] * bsz
        for step_i, sc in enumerate(scores):
            scf = sc.float()
            top2 = torch.topk(scf, k=2, dim=-1).values
            step_margins.append((top2[:, 0] - top2[:, 1]).cpu().tolist())
            if step_i == 0:
                p0 = F.softmax(scf, dim=-1)
                ent = -(p0 * torch.log(p0.clamp(min=1e-12))).sum(dim=-1)
                first_ents = ent.cpu().tolist()

        for bi in range(bsz):
            tok_ids = seqs[bi].tolist()
            clean_ids: List[int] = []
            valid_margins: List[float] = []
            for ti, tid in enumerate(tok_ids):
                if tid in stop_ids or tid == tok.pad_token_id:
                    break
                clean_ids.append(tid)
                if ti < t_gen:
                    valid_margins.append(float(step_margins[ti][bi]))
            txt = tok.decode(clean_ids, skip_special_tokens=True).strip()
            txt = txt.split("\n")[0].strip() if txt else ""
            out_texts.append(txt)
            out_ptoks.append(int(pt_list[bi]))
            out_gtoks.append(len(clean_ids))
            out_min_margin.append(round(min(valid_margins) if valid_margins else 0.0, 4))
            out_first_ent.append(round(float(first_ents[bi]), 4))

    tok.padding_side = old_pad_side
    return out_texts, out_ptoks, out_gtoks, out_min_margin, out_first_ent
