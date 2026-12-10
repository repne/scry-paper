from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ScryHeadOutputs:
    s_t: torch.Tensor
    cand_scores: torch.Tensor
    member_logits: torch.Tensor
    member_probs: torch.Tensor
    suff_logits: torch.Tensor
    suff_probs: torch.Tensor
    span_logits: torch.Tensor
    per_head_entropy: torch.Tensor
    per_head_top2_mass: torch.Tensor
    sorted_top6_scores: torch.Tensor
    staged_cand_scores: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None


def pool_candidates_top_m(
    s_t: torch.Tensor,
    cand_spans: Sequence[Sequence[Tuple[int, int]]],
    top_m: int = 8,
    tau: float = 1.0,
) -> torch.Tensor:
    bsz = s_t.shape[0]
    max_k = max((len(spans) for spans in cand_spans), default=0)
    if max_k == 0:
        return s_t.new_zeros((bsz, 0))

    inv_tau = 1.0 / max(float(tau), 1e-4)
    batch_rows: List[torch.Tensor] = []
    for b in range(bsz):
        row_scores: List[torch.Tensor] = []
        spans_b = cand_spans[b]
        for k_idx in range(max_k):
            if k_idx < len(spans_b):
                start, end = spans_b[k_idx]
                if end > start:
                    seg = s_t[b, start:end]
                    m_eff = min(int(top_m), end - start)
                    top_vals = torch.topk(seg, k=m_eff, dim=-1).values
                    row_scores.append(torch.logsumexp(top_vals * inv_tau, dim=-1))
                    continue
            row_scores.append(s_t.new_tensor(-1e4))
        batch_rows.append(torch.stack(row_scores, dim=0))
    return torch.stack(batch_rows, dim=0)


def compute_multi_positive_set_loss(
    cand_scores: torch.Tensor,
    gold_mask: torch.Tensor,
    cand_valid_mask: torch.Tensor,
    margin: float = 1.0,
    margin_weight: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Multi-positive ListNet + margin loss with per-positive denominator {i} U Y^-."""
    bsz = cand_scores.shape[0]
    listnet_losses: List[torch.Tensor] = []
    margin_losses: List[torch.Tensor] = []

    for b in range(bsz):
        valid = cand_valid_mask[b]
        scores_b = cand_scores[b, valid]
        gold_b = gold_mask[b, valid] > 0.5
        pos_scores = scores_b[gold_b]
        neg_scores = scores_b[~gold_b]
        if pos_scores.numel() == 0 or neg_scores.numel() == 0:
            continue

        # Exclude other positives from the softmax denominator so co-required hops don't suppress each other.
        lse_neg = torch.logsumexp(neg_scores, dim=0)
        listnet_losses.append(F.softplus(lse_neg - pos_scores).mean())

        diff = pos_scores.unsqueeze(1) - neg_scores.unsqueeze(0)
        margin_losses.append(F.relu(float(margin) - diff).mean())

    zero = cand_scores.sum() * 0.0
    loss_listnet = torch.stack(listnet_losses).mean() if listnet_losses else zero
    loss_margin = torch.stack(margin_losses).mean() if margin_losses else zero
    total = loss_listnet + float(margin_weight) * loss_margin
    return total, loss_listnet, loss_margin


def compute_head_distribution_stats(
    r: torch.Tensor,
    cand_token_mask: torch.Tensor,
    cand_spans: Sequence[Sequence[Tuple[int, int]]],
    cand_scores: torch.Tensor,
    cand_valid_mask: torch.Tensor,
    top_k_scores: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, n_heads, _ = r.shape

    n_cand_tok = cand_token_mask.sum(dim=-1, keepdim=True).clamp(min=2).float()
    log_denom = torch.log(n_cand_tok)
    r_safe = r.clamp(min=1e-8)
    ent_terms = torch.where(
        cand_token_mask.unsqueeze(1),
        -r * torch.log(r_safe),
        torch.zeros_like(r),
    )
    per_head_entropy = ent_terms.sum(dim=-1) / log_denom

    top2_rows: List[torch.Tensor] = []
    for b in range(bsz):
        spans_b = cand_spans[b]
        if not spans_b:
            top2_rows.append(r.new_zeros((n_heads,)))
            continue
        mass_list: List[torch.Tensor] = []
        for s, e in spans_b:
            if e > s:
                mass_list.append(r[b, :, s:e].sum(dim=-1))
            else:
                mass_list.append(r.new_zeros((n_heads,)))
        cand_masses = torch.stack(mass_list, dim=-1)
        k_top = min(2, cand_masses.shape[-1])
        top2_rows.append(torch.topk(cand_masses, k=k_top, dim=-1).values.sum(dim=-1))
    per_head_top2_mass = torch.stack(top2_rows, dim=0)

    top6_rows: List[torch.Tensor] = []
    for b in range(bsz):
        valid = cand_valid_mask[b]
        sc = cand_scores[b, valid]
        if sc.numel() == 0:
            top6_rows.append(cand_scores.new_zeros((top_k_scores,)))
            continue
        sorted_sc, _ = torch.sort(sc, descending=True)
        if sorted_sc.numel() >= top_k_scores:
            top6_rows.append(sorted_sc[:top_k_scores])
        else:
            pad_val = sorted_sc[-1:].expand(top_k_scores - sorted_sc.numel())
            top6_rows.append(torch.cat([sorted_sc, pad_val], dim=0))
    sorted_top6_scores = torch.stack(top6_rows, dim=0)

    return per_head_entropy, per_head_top2_mass, sorted_top6_scores


def select_dynamic_k(
    scores: Sequence[float],
    probs: Sequence[float],
    tau_sel: float = 0.5,
    min_k: int = 2,
    max_k: int = 4,
) -> List[int]:
    n = len(scores)
    if n == 0:
        return []
    ranked = sorted(range(n), key=lambda i: float(scores[i]), reverse=True)
    above = [i for i in ranked if float(probs[i]) > float(tau_sel)]
    k_lo = min(int(min_k), n)
    k_hi = min(int(max_k), n)
    if len(above) < k_lo:
        return ranked[:k_lo]
    if len(above) > k_hi:
        return above[:k_hi]
    return above


def _partition_layer_stages(num_full_layers: int) -> Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int]]:
    if num_full_layers < 3:
        return (0, num_full_layers), (0, num_full_layers), (0, num_full_layers)
    g1 = num_full_layers // 3
    g2 = (2 * num_full_layers) // 3
    if num_full_layers == 8:
        g1, g2 = 2, 5
    return (0, g1), (g1, g2), (g2, num_full_layers)


class ScryHeads(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_full_layers: int,
        num_heads_per_layer: int,
        top_m: int = 8,
        pool_tau: float = 1.0,
        suff_hidden_dim: int = 256,
        suff_dropout: float = 0.1,
        ablation_1a_layer_staged: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_full_layers = int(num_full_layers)
        self.num_heads_per_layer = int(num_heads_per_layer)
        self.total_heads = self.num_full_layers * self.num_heads_per_layer
        self.top_m = int(top_m)
        self.pool_tau = float(pool_tau)
        self.ablation_1a_layer_staged = bool(ablation_1a_layer_staged)

        # Uniform 1/M init ensures non-zero step-0 gradients through s_t into all 48 FullAttn heads.
        self.w = nn.Parameter(torch.full((self.total_heads,), 1.0 / self.total_heads, dtype=torch.float32))
        self.b = nn.Parameter(torch.zeros((), dtype=torch.float32))

        self.alpha_0 = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.alpha_1 = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        self.beta_0 = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.register_buffer("tau_sel", torch.tensor(0.5, dtype=torch.float32))

        self.stage_ranges = _partition_layer_stages(self.num_full_layers)
        if self.ablation_1a_layer_staged:
            self.stage_w = nn.ParameterList()
            self.stage_b = nn.ParameterList()
            for lo, hi in self.stage_ranges:
                n_h = max(1, (hi - lo) * self.num_heads_per_layer)
                self.stage_w.append(nn.Parameter(torch.full((n_h,), 1.0 / n_h, dtype=torch.float32)))
                self.stage_b.append(nn.Parameter(torch.zeros((), dtype=torch.float32)))

        # Head 2: sufficiency MLP over [h_{<read_suff>}, per-head entropy, top-2 mass, top-6 scores].
        suff_in_dim = self.hidden_size + 2 * self.total_heads + 6
        self.suff_norm = nn.LayerNorm(suff_in_dim)
        self.suff_mlp = nn.Sequential(
            nn.Linear(suff_in_dim, int(suff_hidden_dim)),
            nn.GELU(),
            nn.Dropout(float(suff_dropout)),
            nn.Linear(int(suff_hidden_dim), 1),
        )
        self.register_buffer("suff_temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("suff_bias", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("tau_stop", torch.tensor(0.5, dtype=torch.float32))

        # Head 3 reuses s_t via a monotone affine transform so bridge supervision sharpens A_tail directly.
        self.span_log_scale = nn.Parameter(torch.zeros((), dtype=torch.float32))
        self.span_bias = nn.Parameter(torch.tensor(-2.0, dtype=torch.float32))

    def forward(
        self,
        r: torch.Tensor,
        h_suff: torch.Tensor,
        cand_token_mask: torch.Tensor,
        cand_spans: Sequence[Sequence[Tuple[int, int]]],
        cand_valid_mask: torch.Tensor,
    ) -> ScryHeadOutputs:
        r_f = r.float()
        log_r = torch.log(r_f.clamp(min=1e-6))

        s_t = torch.einsum("m,bml->bl", self.w, log_r) + self.b
        cand_scores = pool_candidates_top_m(s_t, cand_spans, top_m=self.top_m, tau=self.pool_tau)

        masked_scores = cand_scores.masked_fill(~cand_valid_mask, float("-inf"))
        max_scores = masked_scores.max(dim=-1, keepdim=True).values
        max_scores = torch.where(torch.isfinite(max_scores), max_scores, torch.zeros_like(max_scores))
        member_logits = (
            self.alpha_0 * cand_scores
            + self.alpha_1 * (cand_scores - max_scores)
            + self.beta_0
        )
        member_probs = torch.sigmoid(member_logits)

        staged_scores: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        if self.ablation_1a_layer_staged:
            s_list: List[torch.Tensor] = []
            for st_idx, (lo, hi) in enumerate(self.stage_ranges):
                h_lo = lo * self.num_heads_per_layer
                h_hi = hi * self.num_heads_per_layer
                s_stage_t = torch.einsum("m,bml->bl", self.stage_w[st_idx], log_r[:, h_lo:h_hi, :]) + self.stage_b[st_idx]
                s_list.append(pool_candidates_top_m(s_stage_t, cand_spans, top_m=self.top_m, tau=self.pool_tau))
            staged_scores = (s_list[0], s_list[1], s_list[2])

        per_head_entropy, per_head_top2_mass, sorted_top6_scores = compute_head_distribution_stats(
            r=r_f,
            cand_token_mask=cand_token_mask,
            cand_spans=cand_spans,
            cand_scores=cand_scores,
            cand_valid_mask=cand_valid_mask,
            top_k_scores=6,
        )
        suff_feat = torch.cat(
            [h_suff.float(), per_head_entropy, per_head_top2_mass, sorted_top6_scores],
            dim=-1,
        )
        suff_logits = self.suff_mlp(self.suff_norm(suff_feat)).squeeze(-1)
        temp = self.suff_temperature.clamp(min=1e-3)
        suff_probs = torch.sigmoid((suff_logits + self.suff_bias) / temp)

        span_scale = torch.exp(self.span_log_scale.clamp(min=-4.0, max=4.0))
        span_logits = span_scale * s_t + self.span_bias

        return ScryHeadOutputs(
            s_t=s_t,
            cand_scores=cand_scores,
            member_logits=member_logits,
            member_probs=member_probs,
            suff_logits=suff_logits,
            suff_probs=suff_probs,
            span_logits=span_logits,
            per_head_entropy=per_head_entropy,
            per_head_top2_mass=per_head_top2_mass,
            sorted_top6_scores=sorted_top6_scores,
            staged_cand_scores=staged_scores,
        )

    def compute_losses(
        self,
        outputs: ScryHeadOutputs,
        gold_mask: torch.Tensor,
        cand_valid_mask: torch.Tensor,
        sufficient: torch.Tensor,
        cand_token_mask: torch.Tensor,
        bridge_token_labels: torch.Tensor,
        has_bridge_span: torch.Tensor,
        gold_hop_orders: Optional[Sequence[Sequence[int]]] = None,
        margin: float = 1.0,
        margin_weight: float = 0.5,
        member_bce_weight: float = 0.5,
        suff_weight: float = 1.0,
        span_weight: float = 0.5,
        span_pos_weight: float = 20.0,
        ablation_1a_weight: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        bsz = outputs.cand_scores.shape[0]
        zero = outputs.s_t.sum() * 0.0

        loss_set, loss_listnet, loss_margin = compute_multi_positive_set_loss(
            cand_scores=outputs.cand_scores,
            gold_mask=gold_mask,
            cand_valid_mask=cand_valid_mask,
            margin=margin,
            margin_weight=margin_weight,
        )

        member_losses: List[torch.Tensor] = []
        for b in range(bsz):
            valid = cand_valid_mask[b]
            if valid.any():
                member_losses.append(
                    F.binary_cross_entropy_with_logits(
                        outputs.member_logits[b, valid],
                        gold_mask[b, valid].float(),
                    )
                )
        loss_member = torch.stack(member_losses).mean() if member_losses else zero
        loss_head1 = loss_set + float(member_bce_weight) * loss_member

        loss_ablation_1a = zero
        if self.ablation_1a_layer_staged and outputs.staged_cand_scores is not None:
            s_early, s_mid, s_late = outputs.staged_cand_scores
            max_k = gold_mask.shape[1]
            mask_h1 = torch.zeros_like(gold_mask)
            mask_h12 = torch.zeros_like(gold_mask)
            if gold_hop_orders is not None:
                for b, hop_ord in enumerate(gold_hop_orders):
                    if len(hop_ord) >= 1 and 0 <= hop_ord[0] < max_k:
                        mask_h1[b, hop_ord[0]] = 1.0
                        mask_h12[b, hop_ord[0]] = 1.0
                    if len(hop_ord) >= 2 and 0 <= hop_ord[1] < max_k:
                        mask_h12[b, hop_ord[1]] = 1.0
            else:
                mask_h1 = gold_mask
                mask_h12 = gold_mask

            l_early, _, _ = compute_multi_positive_set_loss(
                s_early, mask_h1, cand_valid_mask, margin=margin, margin_weight=margin_weight
            )
            l_mid, _, _ = compute_multi_positive_set_loss(
                s_mid, mask_h12, cand_valid_mask, margin=margin, margin_weight=margin_weight
            )
            l_late, _, _ = compute_multi_positive_set_loss(
                s_late, gold_mask, cand_valid_mask, margin=margin, margin_weight=margin_weight
            )
            loss_ablation_1a = (l_early + l_mid + l_late) / 3.0

        valid_suff = sufficient >= 0.0
        if valid_suff.any():
            loss_head2 = F.binary_cross_entropy_with_logits(
                outputs.suff_logits[valid_suff],
                sufficient[valid_suff].float(),
            )
        else:
            loss_head2 = zero

        pos_w = outputs.span_logits.new_tensor(float(span_pos_weight))
        span_losses: List[torch.Tensor] = []
        for b in range(bsz):
            if bool(has_bridge_span[b]):
                tok_mask = cand_token_mask[b]
                if tok_mask.any():
                    span_losses.append(
                        F.binary_cross_entropy_with_logits(
                            outputs.span_logits[b, tok_mask],
                            bridge_token_labels[b, tok_mask].float(),
                            pos_weight=pos_w,
                        )
                    )
        loss_head3 = torch.stack(span_losses).mean() if span_losses else zero

        total_loss = (
            loss_head1
            + float(ablation_1a_weight) * loss_ablation_1a
            + float(suff_weight) * loss_head2
            + float(span_weight) * loss_head3
        )
        return {
            "loss": total_loss,
            "loss_head1": loss_head1,
            "loss_listnet": loss_listnet,
            "loss_margin": loss_margin,
            "loss_member": loss_member,
            "loss_ablation_1a": loss_ablation_1a,
            "loss_head2": loss_head2,
            "loss_head3": loss_head3,
        }
