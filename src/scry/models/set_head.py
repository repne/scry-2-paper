"""Scry 2 link-driven `Top-8` (`162`-subset) set reranker (Head 1B) + stop-gradient count head (Head 1C).

Architecture and training objective:
  - Uniform `M = 8` over Head 1A's `Top-8` candidates `pi_{1:8}`, enumerating all
    `sum_{c=1..4} C(8, c) = 162` non-empty subsets of size `1..4`.
  - Final-layer candidate vectors `u_i = sum_{t in I_{pi_i}} softmax_t(s_t) h_t^{(L_last)}`.
  - Directed cross-candidate entity-link features `(G_ij, G_ji)` strictly from the final 2 FullAttn
    layers, computed over each top candidate's top-8 tokens (`64 x 64` post-`q_norm`/`k_norm`,
    post-MRoPE, `repeat_kv`-expanded scaled dot products; max + mean per head; zero `O(L^2)` work).
  - 2-layer self-attention block (`d_set = 256`, `4` heads, NO positional encoding -> exactly
    permutation-equivariant over `pi_{1:8}`) over `[h_<read_suff>; u_{1:8}]`.
  - `F(S) = sum_i (alpha_un S_{pi_i} + psi_un(u~_i, q~)) + sum_{i<j} psi_pair^sym({i,j})
            + psi_set(q~, e_|S|, sum_i u~_i, max_i u~_i)` with
    `psi_pair^sym({i,j}) = 1/2 [phi(u~_i, u~_j, G_ij, G_ji) + phi(u~_j, u~_i, G_ji, G_ij)]`.
  - `P_full(S) = softmax_S(F(S) / T_set)` with registered buffer `set_temperature` (fit on tune only).
  - Untruncated sufficiency-factored loss on `sufficient == 1` items only:
    `L = I[Y+ in pi_{1:8}] (-log P(S = Y+)) + 0.5 (1 - sum_S P(S) F1(S, Y+))` with hop-balanced weights.
  - Head 1C: 2-layer MLP on `[h_suff.detach(), S_{pi_{1:8}}.detach()]` predicting `c in {1,2,3,4}`.
  - Zero-`tau_sel` decoding: `S_|Y+|` (fixed-k), `S_F1` & `S_F2` (`[162 x 162]` Bayes decodes).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

SET_TOP_M = 8
SET_MAX_SIZE = 4
_NEG = -1.0e4


def enumerate_subsets(m: int = SET_TOP_M, max_size: int = SET_MAX_SIZE) -> List[Tuple[int, ...]]:
    """All non-empty subsets of `range(m)` with size `1..max_size`, ordered by (size, lexicographic)."""
    out: List[Tuple[int, ...]] = []
    for c in range(1, int(max_size) + 1):
        out.extend(itertools.combinations(range(int(m)), c))
    return out


def _f_beta_matrix(memb: torch.Tensor, beta: float) -> torch.Tensor:
    """`M[s_pred, s_true] = (1 + b^2) |S n S'| / (b^2 |S'| + |S|)` over binary memberships `[N, m]`."""
    inter = memb @ memb.t()  # [N, N]
    card = memb.sum(dim=1)  # [N]
    b2 = float(beta) ** 2
    denom = b2 * card.view(1, -1) + card.view(-1, 1)
    return (1.0 + b2) * inter / denom.clamp(min=1e-9)


class SubsetTables(nn.Module):
    """Static subset enumeration tables registered as non-persistent buffers."""

    def __init__(self, m: int = SET_TOP_M, max_size: int = SET_MAX_SIZE) -> None:
        super().__init__()
        self.m = int(m)
        self.max_size = int(max_size)
        subsets = enumerate_subsets(self.m, self.max_size)
        self.subsets: List[Tuple[int, ...]] = subsets
        n_sub = len(subsets)
        pairs = list(itertools.combinations(range(self.m), 2))
        self.pairs: List[Tuple[int, int]] = pairs

        memb = torch.zeros((n_sub, self.m), dtype=torch.float32)
        for s_idx, s in enumerate(subsets):
            for i in s:
                memb[s_idx, i] = 1.0
        pair_memb = torch.zeros((n_sub, len(pairs)), dtype=torch.float32)
        for s_idx, s in enumerate(subsets):
            ss = set(s)
            for p_idx, (i, j) in enumerate(pairs):
                if i in ss and j in ss:
                    pair_memb[s_idx, p_idx] = 1.0
        card = memb.sum(dim=1).long()

        f1_mat = _f_beta_matrix(memb, 1.0)
        u14_mat = 0.25 * torch.eye(n_sub, dtype=torch.float32) + 0.75 * f1_mat
        self.register_buffer("memb", memb, persistent=False)  # [S, m]
        self.register_buffer("pair_memb", pair_memb, persistent=False)  # [S, P]
        self.register_buffer("card", card, persistent=False)  # [S]
        self.register_buffer("pair_i", torch.tensor([p[0] for p in pairs], dtype=torch.long), persistent=False)
        self.register_buffer("pair_j", torch.tensor([p[1] for p in pairs], dtype=torch.long), persistent=False)
        self.register_buffer("f1_matrix", f1_mat, persistent=False)  # [S_pred, S_true]
        self.register_buffer("f2_matrix", _f_beta_matrix(memb, 2.0), persistent=False)  # [S_pred, S_true]
        self.register_buffer("u14_matrix", u14_mat, persistent=False)  # [S_pred, S_true]

    @property
    def n_subsets(self) -> int:
        return len(self.subsets)


@dataclass
class SetHeadOutputs:
    pi: torch.Tensor  # [B, m] candidate index per slot (pool coordinates)
    slot_valid: torch.Tensor  # [B, m] bool
    raw_subset_logits: torch.Tensor  # [B, S] unshifted F(S) (fp32, invalid subsets = -1e4)
    subset_logits: torch.Tensor  # [B, S] F(S) + set_card_bias[|S|-1] (fp32, invalid subsets = -1e4)
    subset_valid: torch.Tensor  # [B, S] bool
    log_probs: torch.Tensor  # [B, S] log P_full(S) = log_softmax(subset_logits / T_set)
    count_logits: torch.Tensor  # [B, 4] Head 1C logits (detached inputs)
    link_features: torch.Tensor  # [B, m, m, F_link] directed G_ij features
    sorted_top_scores: torch.Tensor  # [B, m] S_{pi_{1:m}}


def _masked_softmax(scores: torch.Tensor, mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Softmax over `mask==True` entries; all-masked rows return zeros (never NaN)."""
    neg = torch.full_like(scores, _NEG)
    s = torch.where(mask, scores, neg)
    p = torch.softmax(s, dim=dim) * mask.to(scores.dtype)
    denom = p.sum(dim=dim, keepdim=True).clamp(min=1e-12)
    return p / denom


class LinkSetHead(nn.Module):
    """Head 1B: link-driven `Top-8` (`162`-subset) set reranker + Head 1C stop-gradient count head."""

    def __init__(
        self,
        hidden_size: int,
        num_link_layers: int = 2,
        num_q_heads: int = 8,
        m: int = SET_TOP_M,
        max_size: int = SET_MAX_SIZE,
        link_tokens: int = 8,
        d_set: int = 256,
        n_set_heads: int = 4,
        n_set_layers: int = 2,
        card_emb_dim: int = 32,
        count_hidden: int = 256,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.m = int(m)
        self.max_size = int(max_size)
        self.link_tokens = int(link_tokens)
        self.d_set = int(d_set)
        self.num_link_layers = int(num_link_layers)
        self.num_q_heads = int(num_q_heads)
        self.link_feat_dim = 2 * self.num_link_layers * self.num_q_heads  # (max, mean) per (layer, head)

        self.tables = SubsetTables(self.m, self.max_size)

        self.u_proj = nn.Linear(self.hidden_size, self.d_set)
        self.q_proj = nn.Linear(self.hidden_size, self.d_set)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=self.d_set,
            nhead=int(n_set_heads),
            dim_feedforward=4 * self.d_set,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.set_encoder = nn.TransformerEncoder(
            enc_layer, num_layers=int(n_set_layers), enable_nested_tensor=False
        )
        self.set_norm = nn.LayerNorm(self.d_set)

        self.alpha_un = nn.Parameter(torch.tensor(1.0))
        self.psi_un = nn.Sequential(
            nn.Linear(3 * self.d_set, self.d_set), nn.GELU(), nn.Linear(self.d_set, 1)
        )
        self.link_norm = nn.LayerNorm(self.link_feat_dim)
        self.phi = nn.Sequential(
            nn.Linear(3 * self.d_set + 2 * self.link_feat_dim, self.d_set),
            nn.GELU(),
            nn.Linear(self.d_set, 1),
        )
        self.card_emb = nn.Embedding(self.max_size + 1, int(card_emb_dim))
        self.psi_set = nn.Sequential(
            nn.Linear(3 * self.d_set + int(card_emb_dim), self.d_set),
            nn.GELU(),
            nn.Linear(self.d_set, 1),
        )
        # Head 1C (stop-gradient 1D count head): reads [h_suff.detach(), sorted top-m scores (rel), slot_valid].
        self.count_mlp = nn.Sequential(
            nn.Linear(self.hidden_size + 2 * self.m, int(count_hidden)),
            nn.GELU(),
            nn.Linear(int(count_hidden), self.max_size),
        )

        # T_set > 0 and per-cardinality debiasing vector b_card[|S|-1], fit strictly on `musique_dev_tune`
        # (never trained by gradient descent; b_card stays 0 during E2E training and debiases training
        # importance weights `card_weights` post-hoc).
        self.register_buffer("set_temperature", torch.tensor(1.0, dtype=torch.float32))
        self.register_buffer("set_card_bias", torch.zeros(self.max_size, dtype=torch.float32))

        # Small-init last layers so the initial F(S) is dominated by the unary Head-1A prior.
        for mod in (self.psi_un[-1], self.phi[-1], self.psi_set[-1]):
            nn.init.normal_(mod.weight, std=1e-3)
            nn.init.zeros_(mod.bias)

    # ------------------------------------------------------------------
    # Building blocks
    # ------------------------------------------------------------------
    def select_top_candidates(
        self, cand_scores: torch.Tensor, cand_valid_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(pi [B, m], slot_valid [B, m], sorted_scores [B, m])` by Head-1A candidate score."""
        bsz, k_count = cand_scores.shape
        masked = cand_scores.float().masked_fill(~cand_valid_mask, float("-inf"))
        m_eff = min(self.m, k_count)
        top_vals, top_idx = torch.topk(masked, k=m_eff, dim=-1, sorted=True)
        if m_eff < self.m:
            pad = self.m - m_eff
            top_idx = torch.cat([top_idx, top_idx.new_zeros((bsz, pad))], dim=-1)
            top_vals = torch.cat([top_vals, top_vals.new_full((bsz, pad), float("-inf"))], dim=-1)
        slot_valid = torch.isfinite(top_vals)
        sorted_scores = torch.where(slot_valid, top_vals, torch.zeros_like(top_vals))
        return top_idx, slot_valid, sorted_scores

    def pool_candidate_vectors(
        self,
        h_last: torch.Tensor,
        s_t: torch.Tensor,
        token_to_cand: torch.Tensor,
        pi: torch.Tensor,
        slot_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """`u_i = sum_{t in I_pi_i} softmax_t(s_t) h_t` and per-slot token membership `[B, m, L]`."""
        tok_in_slot = (token_to_cand.unsqueeze(1) == pi.unsqueeze(-1)) & slot_valid.unsqueeze(-1)
        w = _masked_softmax(s_t.float().unsqueeze(1).expand_as(tok_in_slot), tok_in_slot, dim=-1)
        u = torch.bmm(w, h_last.float())  # [B, m, D]
        return u, tok_in_slot

    def compute_link_features(
        self,
        qk_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        s_t: torch.Tensor,
        tok_in_slot: torch.Tensor,
        num_key_value_groups: int,
        scaling: float,
    ) -> torch.Tensor:
        """Directed `G[b, i, j]` = (max, mean) over `top-8(i) x top-8(j)` scaled logits per (layer, head)."""
        bsz, m, seq_len = tok_in_slot.shape
        n_tok = self.link_tokens
        s_masked = s_t.float().unsqueeze(1).expand(bsz, m, seq_len).masked_fill(~tok_in_slot, float("-inf"))
        k_eff = min(n_tok, seq_len)
        top_v, top_pos = torch.topk(s_masked, k=k_eff, dim=-1)  # [B, m, n_tok]
        tok_valid = torch.isfinite(top_v)  # [B, m, n_tok]
        if k_eff < n_tok:
            pad = n_tok - k_eff
            top_pos = torch.cat([top_pos, top_pos.new_zeros((bsz, m, pad))], dim=-1)
            tok_valid = torch.cat([tok_valid, tok_valid.new_zeros((bsz, m, pad))], dim=-1)
        flat_pos = top_pos.reshape(bsz, m * n_tok)  # [B, m*n]
        flat_valid = tok_valid.reshape(bsz, m * n_tok)  # [B, m*n]
        pair_valid = flat_valid.unsqueeze(-1) & flat_valid.unsqueeze(-2)  # [B, mn, mn]

        feats: List[torch.Tensor] = []
        for q_states, k_states in qk_layers:
            # q_states: [B, H_q, L, D]; k_states: [B, H_kv, L, D] (post-norm, post-RoPE).
            h_q = int(q_states.shape[1])
            d_h = int(q_states.shape[-1])
            idx_q = flat_pos.view(bsz, 1, m * n_tok, 1).expand(bsz, h_q, m * n_tok, d_h)
            q_sel = torch.gather(q_states.float(), 2, idx_q)  # [B, H_q, mn, D]
            h_kv = int(k_states.shape[1])
            idx_k = flat_pos.view(bsz, 1, m * n_tok, 1).expand(bsz, h_kv, m * n_tok, d_h)
            k_sel = torch.gather(k_states.float(), 2, idx_k)  # [B, H_kv, mn, D]
            if num_key_value_groups > 1:
                k_sel = k_sel.repeat_interleave(int(num_key_value_groups), dim=1)  # [B, H_q, mn, D]
            logits = torch.matmul(q_sel, k_sel.transpose(-1, -2)) * float(scaling)  # [B, H_q, mn, mn]
            pv = pair_valid.unsqueeze(1)
            lg = logits.view(bsz, h_q, m, n_tok, m, n_tok)
            pv6 = pv.view(bsz, 1, m, n_tok, m, n_tok)
            lg_max = lg.masked_fill(~pv6, float("-inf")).amax(dim=(3, 5))  # [B, H_q, m, m]
            cnt = pv6.to(lg.dtype).sum(dim=(3, 5))
            lg_mean = (lg * pv6.to(lg.dtype)).sum(dim=(3, 5)) / cnt.clamp(min=1.0)
            any_valid = cnt > 0
            lg_max = torch.where(any_valid, lg_max, torch.zeros_like(lg_max))
            lg_mean = torch.where(any_valid, lg_mean, torch.zeros_like(lg_mean))
            feats.append(lg_max.permute(0, 2, 3, 1))  # [B, m, m, H_q]
            feats.append(lg_mean.permute(0, 2, 3, 1))
        return torch.cat(feats, dim=-1)  # [B, m, m, 2 * n_layers * H_q]

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        h_last: torch.Tensor,
        h_suff: torch.Tensor,
        s_t: torch.Tensor,
        cand_scores: torch.Tensor,
        cand_valid_mask: torch.Tensor,
        token_to_cand: torch.Tensor,
        qk_layers: Sequence[Tuple[torch.Tensor, torch.Tensor]],
        num_key_value_groups: int,
        scaling: float,
        pi: Optional[torch.Tensor] = None,
        slot_valid: Optional[torch.Tensor] = None,
    ) -> SetHeadOutputs:
        if pi is None or slot_valid is None:
            pi, slot_valid, sorted_scores = self.select_top_candidates(cand_scores, cand_valid_mask)
        elif cand_scores.shape[1] == 0:
            sorted_scores = cand_scores.new_zeros((cand_scores.shape[0], pi.shape[1]), dtype=torch.float32)
            slot_valid = torch.zeros_like(slot_valid, dtype=torch.bool)
        else:
            sorted_scores = torch.gather(cand_scores.float(), 1, pi.clamp(min=0, max=cand_scores.shape[1] - 1))
            sorted_scores = torch.where(slot_valid, sorted_scores, torch.zeros_like(sorted_scores))

        u, tok_in_slot = self.pool_candidate_vectors(h_last, s_t, token_to_cand, pi, slot_valid)
        g = self.compute_link_features(
            qk_layers, s_t, tok_in_slot, num_key_value_groups=num_key_value_groups, scaling=scaling
        )  # [B, m, m, F]
        pair_slot_valid = slot_valid.unsqueeze(-1) & slot_valid.unsqueeze(-2)
        g = torch.where(pair_slot_valid.unsqueeze(-1), g, torch.zeros_like(g))

        # 2-layer set encoder over [q; u_1..u_m] (no positional encodings -> permutation-equivariant).
        tokens = torch.cat([self.q_proj(h_suff.float()).unsqueeze(1), self.u_proj(u)], dim=1)  # [B, 1+m, d]
        pad_mask = torch.cat([slot_valid.new_zeros((slot_valid.shape[0], 1)), ~slot_valid], dim=1)
        enc = self.set_norm(self.set_encoder(tokens, src_key_padding_mask=pad_mask))
        q_t = enc[:, 0, :]  # [B, d]
        u_t = enc[:, 1:, :]  # [B, m, d]

        bsz, m, d = u_t.shape
        # Unary potentials.
        q_exp = q_t.unsqueeze(1).expand(bsz, m, d)
        unary = self.alpha_un * sorted_scores + self.psi_un(torch.cat([u_t, q_exp, u_t * q_exp], dim=-1)).squeeze(-1)
        unary = torch.where(slot_valid, unary, torch.zeros_like(unary))  # [B, m]

        # Directed pair potential phi(u_i, u_j, G_ij, G_ji) over all ordered (i, j), then symmetrize.
        g_n = self.link_norm(g)
        g_t = g_n.transpose(1, 2)  # G_ji at [i, j]
        ui = u_t.unsqueeze(2).expand(bsz, m, m, d)
        uj = u_t.unsqueeze(1).expand(bsz, m, m, d)
        phi_dir = self.phi(torch.cat([ui, uj, ui * uj, g_n, g_t], dim=-1)).squeeze(-1)  # [B, m, m]
        pair_sym = 0.5 * (phi_dir + phi_dir.transpose(1, 2))
        tb = self.tables
        pair_vals = pair_sym[:, tb.pair_i, tb.pair_j]  # [B, P]

        # Set potential psi_set(q~, e_|S|, sum u~, max u~) for every subset.
        memb = tb.memb.to(u_t.dtype)  # [S, m]
        n_sub = memb.shape[0]
        sum_u = torch.einsum("sm,bmd->bsd", memb, u_t)  # [B, S, d]
        member_mask = memb.bool().view(1, n_sub, m, 1)
        u_rep = u_t.unsqueeze(1).expand(bsz, n_sub, m, d)
        max_u = u_rep.masked_fill(~member_mask, float("-inf")).amax(dim=2)  # [B, S, d]
        max_u = torch.where(torch.isfinite(max_u), max_u, torch.zeros_like(max_u))
        card_e = self.card_emb(tb.card).unsqueeze(0).expand(bsz, n_sub, -1)  # [B, S, e]
        q_sub = q_t.unsqueeze(1).expand(bsz, n_sub, d)
        set_pot = self.psi_set(torch.cat([q_sub, card_e, sum_u, max_u], dim=-1)).squeeze(-1)  # [B, S]

        raw_logits = unary @ memb.t() + pair_vals @ tb.pair_memb.to(pair_vals.dtype).t() + set_pot  # [B, S]
        subset_valid = ((memb.view(1, n_sub, m) <= slot_valid.view(bsz, 1, m).to(memb.dtype))).all(dim=-1)
        neg_fill = torch.full_like(raw_logits.float(), _NEG)
        raw_subset_logits = torch.where(subset_valid, raw_logits.float(), neg_fill)
        card_bias_per_sub = self.set_card_bias[(tb.card - 1).clamp(min=0, max=self.max_size - 1)].to(
            raw_subset_logits.dtype
        )
        subset_logits = torch.where(subset_valid, raw_subset_logits + card_bias_per_sub.unsqueeze(0), neg_fill)
        temp = self.set_temperature.clamp(min=1e-3)
        log_probs = torch.log_softmax(subset_logits / temp, dim=-1)

        # Head 1C: exact stop-gradient count head (sort valid scores descending so explicit `pi`
        # orderings such as bidir_ensemble keep `0 >= r_2 >= ... >= r_m` strictly on-distribution).
        valid_scores_det = torch.where(
            slot_valid, sorted_scores.detach(), torch.full_like(sorted_scores, float("-inf"))
        )
        desc_scores, desc_idx = torch.sort(valid_scores_det, dim=-1, descending=True)
        desc_valid = torch.gather(slot_valid, 1, desc_idx)
        top1_score = torch.where(desc_valid[:, :1], desc_scores[:, :1], torch.zeros_like(desc_scores[:, :1]))
        rel_scores = torch.where(desc_valid, desc_scores - top1_score, torch.zeros_like(desc_scores))
        count_in = torch.cat([h_suff.detach().float(), rel_scores, desc_valid.to(rel_scores.dtype)], dim=-1)
        count_logits = self.count_mlp(count_in)

        return SetHeadOutputs(
            pi=pi,
            slot_valid=slot_valid,
            raw_subset_logits=raw_subset_logits,
            subset_logits=subset_logits,
            subset_valid=subset_valid,
            log_probs=log_probs,
            count_logits=count_logits,
            link_features=g,
            sorted_top_scores=sorted_scores,
        )

    # ------------------------------------------------------------------
    # Losses
    # ------------------------------------------------------------------
    def compute_losses(
        self,
        out: SetHeadOutputs,
        gold_mask: torch.Tensor,
        sufficient: torch.Tensor,
        card_weights: Optional[Sequence[float]] = None,
        f1_weight: float = 0.5,
    ) -> Dict[str, torch.Tensor]:
        """Untruncated sufficiency-factored Head-1B loss + Head-1C count CE (both `sufficient == 1` only)."""
        tb = self.tables
        memb = tb.memb  # [S, m]
        bsz = gold_mask.shape[0]
        gold = gold_mask.float()
        n_gold = gold.sum(dim=-1)  # untruncated |Y+| [B]
        if gold.shape[1] == 0:
            gold_slot = gold.new_zeros((bsz, out.pi.shape[1]))
        else:
            gold_slot = (
                torch.gather(gold, 1, out.pi.clamp(min=0, max=gold.shape[1] - 1)) * out.slot_valid.float()
            )  # [B, m]
        n_gold_in_top = gold_slot.sum(dim=-1)

        active = (sufficient > 0.5) & (n_gold >= 1)  # [B]
        contained = active & (n_gold_in_top == n_gold) & (n_gold <= float(self.max_size))

        # Target subset index (exists iff contained).
        match = (memb.view(1, -1, self.m) == gold_slot.view(bsz, 1, self.m)).all(dim=-1)  # [B, S]
        target_idx = torch.argmax(match.to(torch.int64), dim=-1)
        log_p_target = torch.gather(out.log_probs, 1, target_idx.view(-1, 1)).squeeze(-1)
        nll = torch.where(contained, -log_p_target, torch.zeros_like(log_p_target))

        inter = gold_slot @ memb.t()  # [B, S]
        card = tb.card.to(inter.dtype).view(1, -1)
        f1 = 2.0 * inter / (card + n_gold.view(-1, 1)).clamp(min=1e-9)  # F1 against UNTRUNCATED Y+
        probs = out.log_probs.exp()
        exp_f1 = (probs * f1).sum(dim=-1)
        f1_term = float(f1_weight) * (1.0 - exp_f1)

        if card_weights is None:
            w_item = torch.ones_like(n_gold)
        else:
            cw = torch.tensor([float(x) for x in card_weights], dtype=n_gold.dtype, device=n_gold.device)
            card_idx = (n_gold.clamp(min=1, max=len(card_weights)) - 1).long()
            w_item = cw[card_idx]
        w_act = w_item * active.float()
        denom = w_act.sum()

        per_item = nll + f1_term
        if bool(denom.item() > 0):
            loss_set = (per_item * w_act).sum() / denom
        else:
            loss_set = out.subset_logits.sum() * 0.0

        # Head 1C: count CE on sufficient==1 items (target = min(|Y+|, 4) - 1); inputs already detached.
        cnt_target = (n_gold.clamp(min=1, max=self.max_size) - 1).long()
        cnt_ce = F.cross_entropy(out.count_logits.float(), cnt_target, reduction="none")
        n_act = active.float().sum()
        if bool(n_act.item() > 0):
            loss_count = (cnt_ce * active.float()).sum() / n_act
        else:
            loss_count = out.count_logits.sum() * 0.0

        return {
            "loss_head1b": loss_set,
            "loss_head1c": loss_count,
            "head1b_contained_frac": (contained.float().sum() / active.float().sum().clamp(min=1.0)).detach(),
            "head1b_nll": (nll.sum() / contained.float().sum().clamp(min=1.0)).detach(),
            "head1b_exp_f1": ((exp_f1 * active.float()).sum() / active.float().sum().clamp(min=1.0)).detach(),
        }

    # ------------------------------------------------------------------
    # Zero-tau_sel decoding
    # ------------------------------------------------------------------
    @torch.no_grad()
    def decode(
        self,
        out: SetHeadOutputs,
        row: int = 0,
        *,
        utility: str = "bayes_f1",
        temperature_override: Optional[float] = None,
        card_bias_override: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Decode `S_|Y+|` (k=1..4), `S_F1` (or `U_{1/4}`), `S_F2`, and Head-1C prefix for one batch row."""
        if temperature_override is None and card_bias_override is None:
            lp = out.log_probs[row]
        else:
            raw_lg = out.raw_subset_logits[row].float()
            valid = out.subset_valid[row]
            cb_vals = (
                list(card_bias_override)
                if card_bias_override is not None
                else self.set_card_bias.detach().float().cpu().tolist()
            )
            cb = torch.tensor(cb_vals, dtype=torch.float32, device=raw_lg.device)
            card_idx = (self.tables.card.to(raw_lg.device) - 1).clamp(min=0, max=self.max_size - 1)
            adj = torch.where(valid, raw_lg + cb[card_idx], torch.full_like(raw_lg, _NEG))
            temp = max(
                float(
                    temperature_override
                    if temperature_override is not None
                    else self.set_temperature.detach().cpu().item()
                ),
                1e-3,
            )
            lp = torch.log_softmax(adj / temp, dim=-1)
        return decode_from_log_probs(
            log_probs=lp,
            subset_valid=out.subset_valid[row],
            pi=out.pi[row],
            slot_valid=out.slot_valid[row],
            count_logits=out.count_logits[row],
            tables=self.tables,
            utility=utility,
        )


@torch.no_grad()
def decode_from_log_probs(
    log_probs: torch.Tensor,
    subset_valid: torch.Tensor,
    pi: torch.Tensor,
    slot_valid: torch.Tensor,
    count_logits: Optional[torch.Tensor],
    tables: SubsetTables,
    top_n_subsets: int = 5,
    utility: str = "bayes_f1",
) -> Dict[str, Any]:
    """Shared Bayes decoder over the `162` subsets supporting `"bayes_f1"` and `"u_1_4"`."""
    eff_utility = str(utility)
    if eff_utility not in ("bayes_f1", "u_1_4"):
        raise ValueError(f"Unknown set decode utility={eff_utility!r}; expected 'bayes_f1' or 'u_1_4'")
    t_dev = tables.card.device
    log_probs = log_probs.to(device=t_dev)
    subset_valid = subset_valid.to(device=t_dev)
    pi = pi.to(device=t_dev)
    slot_valid = slot_valid.to(device=t_dev)
    if count_logits is not None:
        count_logits = count_logits.to(device=t_dev)
    pi_list = [int(x) for x in pi.tolist()]
    valid_cands = [pi_list[i] for i in range(len(pi_list)) if bool(slot_valid[i].item())]
    n_valid_slots = len(valid_cands)

    if not bool(subset_valid.any().item()) or n_valid_slots == 0:
        count_pred_empty: Optional[int] = (
            int(torch.argmax(count_logits).item()) + 1 if count_logits is not None else None
        )
        return {
            "set_top_m_cands": [],
            "set_selected_by_k": {},
            "set_selected_f1": [],
            "set_selected_f2": [],
            "set_selected_map": [],
            "set_expected_f1_best": 0.0,
            "set_decode_utility": eff_utility,
            "set_top_subsets": [],
            "count_pred": count_pred_empty,
            "count_selected": [],
        }

    lp = log_probs.float().masked_fill(~subset_valid, float("-inf"))
    probs = torch.softmax(lp, dim=-1)

    def _to_cands(s_idx: int) -> List[int]:
        return [pi_list[i] for i in tables.subsets[int(s_idx)]]

    by_k: Dict[int, List[int]] = {}
    for k in range(1, tables.max_size + 1):
        mask_k = subset_valid & (tables.card == k)
        if bool(mask_k.any()):
            s_best = int(torch.argmax(lp.masked_fill(~mask_k, float("-inf"))).item())
            by_k[k] = _to_cands(s_best)

    util_mat = tables.u14_matrix if eff_utility == "u_1_4" else tables.f1_matrix
    exp_f1 = probs @ util_mat.t()  # E_{S'~P}[U(S, S')]
    exp_f2 = probs @ tables.f2_matrix.t()  # E_{S'~P}[F2(S_pred=S, S_true=S')]
    exp_f1 = exp_f1.masked_fill(~subset_valid, float("-inf"))
    exp_f2 = exp_f2.masked_fill(~subset_valid, float("-inf"))
    s_f1 = int(torch.argmax(exp_f1).item())
    s_f2 = int(torch.argmax(exp_f2).item())
    s_map = int(torch.argmax(lp).item())

    count_pred: Optional[int] = None
    count_sel: List[int] = []
    if count_logits is not None:
        count_pred = int(torch.argmax(count_logits).item()) + 1
        count_sel = valid_cands[: max(1, min(count_pred, n_valid_slots))]

    top_vals, top_idx = torch.topk(probs, k=min(int(top_n_subsets), int(probs.numel())))
    top_subsets = [
        {"cands": _to_cands(int(si)), "prob": float(pv)}
        for pv, si in zip(top_vals.tolist(), top_idx.tolist())
        if bool(subset_valid[int(si)].item())
    ]
    return {
        "set_top_m_cands": valid_cands,
        "set_selected_by_k": by_k,
        "set_selected_f1": _to_cands(s_f1),
        "set_selected_f2": _to_cands(s_f2),
        "set_selected_map": _to_cands(s_map),
        "set_expected_f1_best": float(exp_f1[s_f1].item()),
        "set_decode_utility": eff_utility,
        "set_top_subsets": top_subsets,
        "count_pred": count_pred,
        "count_selected": count_sel,
    }


def compute_map_card_bias(
    set_card_bias: Sequence[float],
    pi_tune: Sequence[float],
    tau_prior: float,
) -> Tuple[List[float], List[float]]:
    """Compute prior-debiased MAP cardinality bias `map_card_bias[c-1] = set_card_bias[c-1] - tau_prior * log(pi_tune(c))`.

    For any cardinality `c` with `pi_tune(c) == 0` (unsupported in `musique_dev_tune`, e.g., `c = 1`),
    the prior delta is strictly `0.0` so unsupported cardinalities are never artificially promoted.
    Returns `(map_card_bias, delta_bias)` where `delta_bias[c-1] = map_card_bias[c-1] - set_card_bias[c-1]`.
    """
    n_c = len(set_card_bias)
    if len(pi_tune) != n_c:
        raise ValueError(f"Length mismatch: set_card_bias ({n_c}) vs pi_tune ({len(pi_tune)})")
    tp = float(tau_prior)
    map_bias: List[float] = []
    delta_bias: List[float] = []
    for cb, pi_c in zip(set_card_bias, pi_tune):
        p = float(pi_c)
        d = (-tp * math.log(p)) if p > 0.0 else 0.0
        delta_bias.append(round(d, 6))
        map_bias.append(round(float(cb) + d, 6))
    return map_bias, delta_bias


def compute_hop_balanced_card_weights(
    items: Sequence[Dict[str, Any]],
    max_size: int = SET_MAX_SIZE,
    clip: Tuple[float, float] = (0.25, 4.0),
) -> List[float]:
    """Inverse-frequency `|Y+| in {1..4}` weights over `sufficient == 1` items (mean weight = 1 per item)."""
    counts = [0] * int(max_size)
    for it in items:
        if int(it.get("sufficient", 0) or 0) != 1:
            continue
        g = len(it.get("gold_indices") or [])
        if 1 <= g <= max_size:
            counts[g - 1] += 1
        elif g > max_size:
            counts[max_size - 1] += 1
    total = sum(counts)
    present = [c for c in counts if c > 0]
    if total == 0 or not present:
        return [1.0] * int(max_size)
    n_present = len(present)
    raw = [(total / (n_present * c)) if c > 0 else 1.0 for c in counts]
    raw = [min(max(w, clip[0]), clip[1]) for w in raw]
    mean_w = sum(w * c for w, c in zip(raw, counts)) / float(total)
    return [float(w / mean_w) for w in raw]


def fit_set_temperature(
    subset_logits: Sequence[torch.Tensor],
    target_indices: Sequence[int],
    subset_valid: Sequence[torch.Tensor],
    init_temp: float = 1.0,
    max_iter: int = 200,
) -> Dict[str, float]:
    """Fit `T_set > 0` by minimizing mean NLL of the gold subset (L-BFGS on `log T`, tune split only)."""
    if not subset_logits:
        return {"set_temperature": float(init_temp), "nll_before": float("nan"), "nll_after": float("nan"), "n": 0}
    logits = torch.stack([x.detach().float().cpu() for x in subset_logits])
    valid = torch.stack([v.detach().bool().cpu() for v in subset_valid])
    tgt = torch.tensor([int(t) for t in target_indices], dtype=torch.long)
    logits = logits.masked_fill(~valid, _NEG)

    def _nll(temp: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits / temp, tgt)

    with torch.inference_mode(False), torch.enable_grad():
        log_t = torch.tensor(math.log(max(float(init_temp), 1e-3)), requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=int(max_iter), line_search_fn="strong_wolfe")

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            loss = _nll(log_t.exp())
            loss.backward()
            return loss

        nll_before = float(_nll(torch.tensor(float(init_temp))).item())
        opt.step(_closure)
        t_fit = float(log_t.detach().exp().clamp(min=1e-3, max=1e3).item())
        nll_after = float(_nll(torch.tensor(t_fit)).item())
    return {"set_temperature": t_fit, "nll_before": nll_before, "nll_after": nll_after, "n": int(tgt.numel())}


def fit_set_temperature_and_card_bias(
    raw_subset_logits: Sequence[torch.Tensor],
    subset_valid: Sequence[torch.Tensor],
    gold_slot_masks: Sequence[torch.Tensor],
    n_gold_list: Sequence[int],
    target_indices: Sequence[int],
    tables: SubsetTables,
    init_temp: float = 1.0,
    init_card_weights: Optional[Sequence[float]] = None,
    f1_weight: float = 0.5,
    reg_l2: float = 1e-4,
    max_iter: int = 200,
) -> Dict[str, Any]:
    """Fit post-hoc `(T_set > 0, set_card_bias[0..3])` strictly on `musique_dev_tune` (`suff == 1` pools).

    Optimizes the exact untruncated Head-1B objective:
      `mean_i [ I[Y+_i in pi_{1:8}] (-log P(S = Y+_i)) + f1_weight * (1 - E_{S ~ P}[F1(S, Y+_i)]) ]`
    with `P(S) = softmax((F(S) + b_card[|S|-1]) / T_set)`, pinning the additive softmax gauge at
    `b_card[1] == 0.0` (`|S| = 2`) and initializing `b_card` from centered `-log(init_card_weights)`.
    """
    max_size = int(tables.max_size)
    if init_card_weights is not None and len(init_card_weights) >= max_size:
        w = [max(float(init_card_weights[k]), 1e-6) for k in range(max_size)]
        raw_b0 = [-math.log(wk) for wk in w]
        gauge = raw_b0[1] if max_size >= 2 else raw_b0[0]
        init_bias = [float(x - gauge) for x in raw_b0]
    else:
        init_bias = [0.0] * max_size

    if not raw_subset_logits:
        return {
            "set_temperature": float(init_temp),
            "set_card_bias": list(init_bias),
            "init_card_bias": list(init_bias),
            "obj_before": float("nan"),
            "obj_after": float("nan"),
            "nll_before": float("nan"),
            "nll_after": float("nan"),
            "exp_f1_before": float("nan"),
            "exp_f1_after": float("nan"),
            "n_total": 0,
            "n_contained": 0,
        }

    logits = torch.stack([x.detach().float().cpu() for x in raw_subset_logits])  # [N, S]
    valid = torch.stack([v.detach().bool().cpu() for v in subset_valid])  # [N, S]
    g_slot = torch.stack([g.detach().float().cpu() for g in gold_slot_masks])  # [N, m]
    n_gold = torch.tensor([int(n) for n in n_gold_list], dtype=torch.float32)  # [N]
    tgt_raw = torch.tensor([int(t) for t in target_indices], dtype=torch.long)  # [N] (-1 if not contained)
    contained = tgt_raw >= 0
    tgt_safe = tgt_raw.clamp(min=0)

    memb = tables.memb.detach().float().cpu()  # [S, m]
    card = tables.card.detach().long().cpu()  # [S] in 1..max_size
    card_idx = (card - 1).clamp(min=0, max=max_size - 1)  # [S] in 0..max_size-1

    # Untruncated F1(S, Y+) for every item and subset [N, S].
    inter = g_slot @ memb.t()  # [N, S]
    f1_mat = 2.0 * inter / (card.float().view(1, -1) + n_gold.view(-1, 1)).clamp(min=1e-9)

    b_init_t = torch.tensor(init_bias, dtype=torch.float32)
    neg_fill = torch.full_like(logits, _NEG)
    n_items = int(logits.shape[0])
    row_idx = torch.arange(n_items, dtype=torch.long)
    log_t_lo = math.log(0.05)
    log_t_hi = math.log(20.0)
    pin_idx = 1 if max_size >= 2 else 0
    free_indices = [k for k in range(max_size) if k != pin_idx]

    def _assemble_bias(b_free: torch.Tensor) -> torch.Tensor:
        pieces: List[torch.Tensor] = []
        ptr = 0
        for k in range(max_size):
            if k == pin_idx:
                pieces.append(b_free.new_zeros(()))
            else:
                pieces.append(b_free[ptr])
                ptr += 1
        return torch.stack(pieces, dim=0).clamp(min=-6.0, max=6.0)

    def _eval_terms(temp: torch.Tensor, bias: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        adj = torch.where(valid, logits + bias[card_idx].unsqueeze(0), neg_fill)
        log_p = torch.log_softmax(adj / temp, dim=-1)
        log_p_tgt = log_p[row_idx, tgt_safe]
        nll = torch.where(contained, -log_p_tgt, torch.zeros_like(log_p_tgt))
        exp_f1 = (log_p.exp() * f1_mat).sum(dim=-1)
        obj = (nll + float(f1_weight) * (1.0 - exp_f1)).mean()
        return obj, nll, exp_f1

    with torch.inference_mode(False), torch.enable_grad():
        with torch.no_grad():
            obj_0, nll_0, ef1_0 = _eval_terms(
                torch.tensor(max(float(init_temp), 0.05), dtype=torch.float32),
                torch.zeros(max_size, dtype=torch.float32),
            )

        log_t = torch.tensor(
            max(log_t_lo, min(log_t_hi, math.log(max(float(init_temp), 0.05)))),
            dtype=torch.float32,
            requires_grad=True,
        )
        b_free = torch.tensor([init_bias[k] for k in free_indices], dtype=torch.float32, requires_grad=True)
        opt = torch.optim.LBFGS(
            [log_t, b_free], lr=0.25, max_iter=int(max_iter), line_search_fn="strong_wolfe"
        )

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            temp = log_t.clamp(min=log_t_lo, max=log_t_hi).exp()
            bias = _assemble_bias(b_free)
            obj, _, _ = _eval_terms(temp, bias)
            loss = obj + float(reg_l2) * ((bias - b_init_t) ** 2).mean()
            loss.backward()
            return loss

        opt.step(_closure)

        with torch.no_grad():
            t_fit = float(log_t.clamp(min=log_t_lo, max=log_t_hi).exp().item())
            b_fit_t = _assemble_bias(b_free)
            obj_1, nll_1, ef1_1 = _eval_terms(torch.tensor(t_fit, dtype=torch.float32), b_fit_t)
            n_cont = int(contained.sum().item())
            nll_before = float(nll_0.sum().item() / max(1, n_cont)) if n_cont > 0 else 0.0
            nll_after = float(nll_1.sum().item() / max(1, n_cont)) if n_cont > 0 else 0.0

    return {
        "set_temperature": round(t_fit, 6),
        "set_card_bias": [round(float(x), 6) for x in b_fit_t.tolist()],
        "init_card_bias": [round(float(x), 6) for x in init_bias],
        "gauge_pinned_card": int(pin_idx + 1),
        "f1_weight": float(f1_weight),
        "obj_before": round(float(obj_0.item()), 6),
        "obj_after": round(float(obj_1.item()), 6),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "exp_f1_before": round(float(ef1_0.mean().item()), 6),
        "exp_f1_after": round(float(ef1_1.mean().item()), 6),
        "n_total": n_items,
        "n_contained": n_cont,
    }
