"""Exact O(L) differentiable tail-attention capture and block-diagonal mask builders for Qwen3.5."""

from __future__ import annotations

import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_5 import modeling_qwen3_5 as _qwen35_mod
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5Attention,
    apply_rotary_pos_emb,
    eager_attention_forward,
    repeat_kv,
)

_CPU_FALLBACK_INSTALLED = False


def ensure_qwen35_cpu_fallback() -> None:
    """Route Qwen3.5 GDN/Conv1d ops to reference PyTorch on CPU while preserving CUDA kernels on GPU.

    `transformers==5.24.1` dispatches `causal_conv1d` / `fla` kernels unconditionally when those
    packages are installed, which raises `Expected x.is_cuda() to be true` under `CUDA_VISIBLE_DEVICES=""`.
    """
    global _CPU_FALLBACK_INSTALLED
    if _CPU_FALLBACK_INSTALLED:
        return
    for fn_name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
    ):
        orig_fn = getattr(_qwen35_mod, fn_name, None)
        if orig_fn is None:
            continue
        ref_fn = orig_fn
        while hasattr(ref_fn, "__wrapped__"):
            ref_fn = ref_fn.__wrapped__
        if ref_fn is orig_fn:
            continue

        def _make_dispatch(cuda_fn: Callable[..., Any], cpu_fn: Callable[..., Any]) -> Callable[..., Any]:
            def _dispatch(first_tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                if isinstance(first_tensor, torch.Tensor) and not first_tensor.is_cuda:
                    return cpu_fn(first_tensor, *args, **kwargs)
                return cuda_fn(first_tensor, *args, **kwargs)

            return _dispatch

        setattr(_qwen35_mod, fn_name, _make_dispatch(orig_fn, ref_fn))
    _CPU_FALLBACK_INSTALLED = True


def get_qwen35_text_backbone(model: nn.Module) -> nn.Module:
    """Resolve the underlying `Qwen3_5TextModel` from CausalLM or ConditionalGeneration wrappers."""
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    if not hasattr(inner, "layers"):
        raise ValueError(f"Could not locate transformer layers on {type(model).__name__}")
    return inner


def discover_qwen35_full_attn_layers(model: nn.Module) -> List[Tuple[int, Qwen3_5Attention]]:
    """Config-driven discovery of all FullAttn layers in a Qwen3.5 hybrid model.

    Works out-of-the-box for `Qwen3.5-0.8B` (`6 FullAttn x 8 H_q = 48` heads),
    `Qwen3.5-4B` (`8 FullAttn x 16 H_q = 128` heads), and synthetic unit-test configs.
    """
    backbone = get_qwen35_text_backbone(model)
    full_layers: List[Tuple[int, Qwen3_5Attention]] = []
    for idx, layer in enumerate(backbone.layers):
        attn = getattr(layer, "self_attn", None)
        if isinstance(attn, Qwen3_5Attention):
            full_layers.append((idx, attn))
    if not full_layers:
        raise ValueError("No Qwen3_5Attention FullAttn layers found in model")
    return full_layers


def compute_tail_attention_from_qk(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    num_key_value_groups: int,
    scaling: float,
    tail_positions: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute exact differentiable `O(L)` post-softmax tail attention `A_tail` in fp32.

    Args:
        query_states: `[B, H_q, L, head_dim]` post `q_proj -> chunk -> q_norm -> RoPE`.
        key_states: `[B, H_kv, L, head_dim]` post `k_proj -> k_norm -> RoPE`.
        num_key_value_groups: `H_q // H_kv` (4 on Qwen3.5-0.8B and Qwen3.5-4B).
        scaling: `head_dim ** -0.5` (`1 / sqrt(256)` on Qwen3.5).
        tail_positions: `[B, |r|]` absolute token indices of tail read tokens `<read_*>`.
        attention_mask_2d: Optional `[B, L]` binary padding mask (`1` valid, `0` pad).

    Returns:
        `A_tail`: `[B, H_q, |r|, L]` fp32 post-softmax attention with full autograd graph.
    """
    bsz, h_q, seq_len, head_dim = query_states.shape
    r_len = int(tail_positions.shape[1])

    gather_idx = tail_positions.view(bsz, 1, r_len, 1).expand(bsz, h_q, r_len, head_dim)
    q_tail = torch.gather(query_states, dim=2, index=gather_idx)  # [B, H_q, |r|, D]
    k_rep = repeat_kv(key_states, num_key_value_groups)  # [B, H_q, L, D]

    # Compute logits and softmax strictly in fp32 for numerical stability.
    logits = torch.matmul(q_tail.float(), k_rep.float().transpose(-2, -1)) * float(scaling)

    k_abs = torch.arange(seq_len, device=logits.device, dtype=tail_positions.dtype).view(1, 1, 1, seq_len)
    q_abs = tail_positions.view(bsz, 1, r_len, 1)
    disallowed = k_abs > q_abs  # Intra-tail causal mask: k_abs > q_abs

    if attention_mask_2d is not None:
        pad_mask = (attention_mask_2d == 0).view(bsz, 1, 1, seq_len)
        disallowed = disallowed | pad_mask

    logits = logits.masked_fill(disallowed, float("-inf"))
    return F.softmax(logits, dim=-1, dtype=torch.float32)


def compute_tail_attention_from_hidden(
    self_attn: Qwen3_5Attention,
    hidden_states: torch.Tensor,
    position_embeddings: Tuple[torch.Tensor, torch.Tensor],
    tail_positions: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reference standalone tail-attention path directly from `hidden_states` & `position_embeddings`:
      1. Project `q_raw = q_proj(h_tail)` and split `q_s, _ = chunk(q_raw.view(B, |r|, H_q, 2*D), 2, dim=-1)`
      2. Apply `q_norm(q_s)` and `k_norm(k_all)`
      3. Apply `apply_rotary_pos_emb` at exact tail positions for `q` and full `[0..L-1]` for `k`
      4. Apply `repeat_kv`, intra-tail causal masking (`k_abs > q_abs`), fp32 logits + softmax.
    """
    bsz, seq_len, hidden_size = hidden_states.shape
    r_len = int(tail_positions.shape[1])
    hd = self_attn.head_dim

    # Gather h_tail: [B, |r|, hidden_size]
    h_idx = tail_positions.view(bsz, r_len, 1).expand(bsz, r_len, hidden_size)
    h_tail = torch.gather(hidden_states, dim=1, index=h_idx)

    # 1. Project & split gated Q for tail tokens only; project K for all tokens.
    q_raw = self_attn.q_proj(h_tail)
    q_s, _ = torch.chunk(q_raw.view(bsz, r_len, -1, hd * 2), 2, dim=-1)
    k_all = self_attn.k_proj(hidden_states).view(bsz, seq_len, -1, hd)

    # 2. Apply exact Qwen3.5 RMSNorm on head_dim, then transpose to [B, H, T, D].
    q_s = self_attn.q_norm(q_s).transpose(1, 2)  # [B, H_q, |r|, D]
    k_all = self_attn.k_norm(k_all).transpose(1, 2)  # [B, H_kv, L, D]

    # 3. Apply partial interleaved MRoPE at exact tail positions for Q and full positions for K.
    cos, sin = position_embeddings
    rot_dim = int(cos.shape[-1])
    if cos.shape[0] == 1 and bsz > 1:
        cos_b = cos.expand(bsz, seq_len, rot_dim)
        sin_b = sin.expand(bsz, seq_len, rot_dim)
    else:
        cos_b, sin_b = cos, sin
    rope_idx = tail_positions.view(bsz, r_len, 1).expand(bsz, r_len, rot_dim)
    cos_tail = torch.gather(cos_b, dim=1, index=rope_idx)
    sin_tail = torch.gather(sin_b, dim=1, index=rope_idx)

    q_s, _ = apply_rotary_pos_emb(q_s, q_s, cos_tail, sin_tail)
    _, k_all = apply_rotary_pos_emb(k_all, k_all, cos_b, sin_b)

    # 4. repeat_kv + fp32 logits + intra-tail causal mask + fp32 softmax.
    k_rep = repeat_kv(k_all, self_attn.num_key_value_groups)
    logits = torch.matmul(q_s.float(), k_rep.float().transpose(-2, -1)) * float(self_attn.scaling)

    k_abs = torch.arange(seq_len, device=logits.device, dtype=tail_positions.dtype).view(1, 1, 1, seq_len)
    q_abs = tail_positions.view(bsz, 1, r_len, 1)
    disallowed = k_abs > q_abs
    if attention_mask_2d is not None:
        disallowed = disallowed | (attention_mask_2d == 0).view(bsz, 1, 1, seq_len)
    logits = logits.masked_fill(disallowed, float("-inf"))
    return F.softmax(logits, dim=-1, dtype=torch.float32)


def renormalize_tail_attention(
    attn_tail_layers: Sequence[torch.Tensor],
    cand_token_mask: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Candidate-span renormalization `r_{m, t}` strictly over candidate tokens `t in I_C`.

    Args:
        attn_tail_layers: Sequence of `N_full` tensors `[B, H_q, |r|, L]` (fp32).
        cand_token_mask: `[B, L]` boolean mask (`True` strictly for tokens inside candidates).
        eps: Numerical floor in denominator.

    Returns:
        r: `[B, M, L]` renormalized attention summing to ~1 over `I_C` and strictly `0` outside `I_C`.
        a_qmax: `[B, M, L]` pre-renormalization max-over-tail attention masked to `I_C`.
    """
    attn_all = torch.cat(list(attn_tail_layers), dim=1)  # [B, M, |r|, L]
    a_qmax_full = attn_all.max(dim=2).values  # [B, M, L]
    mask = cand_token_mask.unsqueeze(1).to(dtype=a_qmax_full.dtype)  # [B, 1, L]
    a_cand = a_qmax_full * mask
    denom = a_cand.sum(dim=-1, keepdim=True) + float(eps)
    r = a_cand / denom
    return r, a_cand


def build_block_diag_4d_mask(
    token_to_cand: torch.Tensor,
    query_starts: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build exact 4D additive block-diagonal causal mask `[B, 1, L, L]` for Stage-1b `block_diag_flex`.

    Rules:
      - Candidate token `i` (`token_to_cand[b, i] == k >= 0`) attends causally (`j <= i`)
        ONLY to tokens `j` in the SAME candidate `k` (`token_to_cand[b, j] == k`).
      - Non-candidate prefix/separator tokens (`i < query_starts[b]` and `token_to_cand[b, i] == -1`)
        attend only to themselves (`j == i`), preventing cross-candidate leakage via `<sep>`.
      - Global query + tail tokens (`i >= query_starts[b]`) attend causally (`j <= i`) to ALL
        valid non-padding tokens `j`.
      - Padding tokens attend only to themselves (`j == i`) to avoid all-`-inf` softmax NaNs.
    """
    bsz, seq_len = token_to_cand.shape
    device = token_to_cand.device
    pos = torch.arange(seq_len, device=device)
    causal = pos.view(1, seq_len, 1) >= pos.view(1, 1, seq_len)  # [1, L, L]: q_i >= k_j
    eye = torch.eye(seq_len, device=device, dtype=torch.bool).unsqueeze(0)  # [1, L, L]

    q_cand = token_to_cand.unsqueeze(2)  # [B, L, 1]
    k_cand = token_to_cand.unsqueeze(1)  # [B, 1, L]
    same_cand = (q_cand >= 0) & (q_cand == k_cand) & causal  # [B, L, L]

    is_global_q = pos.view(1, seq_len, 1) >= query_starts.view(bsz, 1, 1)  # [B, L, 1]
    global_allow = is_global_q & causal  # [B, L, L]

    is_sep = (~is_global_q) & (q_cand < 0)  # [B, L, 1]
    sep_allow = is_sep & eye

    allowed = same_cand | global_allow | sep_allow

    if attention_mask_2d is not None:
        valid_q = (attention_mask_2d > 0).view(bsz, seq_len, 1)
        valid_k = (attention_mask_2d > 0).view(bsz, 1, seq_len)
        allowed = (allowed & valid_q & valid_k) | ((~valid_q) & eye)

    min_val = torch.finfo(dtype).min
    mask_4d = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    mask_4d = mask_4d.masked_fill(~allowed.unsqueeze(1), min_val)
    return mask_4d


def build_block_diag_attention_mapping(
    token_to_cand: torch.Tensor,
    query_starts: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor],
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
) -> Dict[str, Any]:
    """Construct `{"full_attention": ..., "linear_attention": ...}` mask dict for `Qwen3_5TextModel`."""
    full_mask: Any = None
    if attn_implementation == "flex_attention" and token_to_cand.is_cuda:
        try:
            from torch.nn.attention.flex_attention import create_block_mask

            bsz, seq_len = token_to_cand.shape
            t2c = token_to_cand
            qst = query_starts
            am2d = attention_mask_2d

            def _mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
                causal = q_idx >= kv_idx
                qc = t2c[b, q_idx]
                kc = t2c[b, kv_idx]
                same_cand = (qc >= 0) & (qc == kc) & causal
                is_glob = q_idx >= qst[b]
                glob_allow = is_glob & causal
                sep_allow = (~is_glob) & (qc < 0) & (q_idx == kv_idx)
                allow = same_cand | glob_allow | sep_allow
                if am2d is not None:
                    vq = am2d[b, q_idx] > 0
                    vk = am2d[b, kv_idx] > 0
                    allow = (allow & vq & vk) | ((~vq) & (q_idx == kv_idx))
                return allow

            full_mask = create_block_mask(
                _mask_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=token_to_cand.device
            )
        except Exception:
            full_mask = None

    if full_mask is None:
        full_mask = build_block_diag_4d_mask(
            token_to_cand=token_to_cand,
            query_starts=query_starts,
            attention_mask_2d=attention_mask_2d,
            dtype=dtype,
        )

    # Linear attention (GDN) accepts 2D [B, L] mask directly via pure tensor multiply (zero .item() graph break).
    return {"full_attention": full_mask, "linear_attention": attention_mask_2d}


def build_cand_bi_4d_mask(
    token_to_cand: torch.Tensor,
    query_starts: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor] = None,
    as_bool: bool = True,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Scry 2 contiguous 3-zone `M_bi` FullAttn mask `[B, 1, L, L]`.

    Zones (per row, `q_pre_end` = first candidate token, `query_start` = start of `<q_sep> Query <read_*>`):
      - `[0, q_pre_end)` (query prefix + its separator): causal `k <= q`.
      - `Z_cand = [q_pre_end, query_start)` (all candidates + inter-candidate separators):
        bidirectional `k < query_start`.
      - `[query_start, L_valid)` (trailing query + tail tokens): causal `k <= q`.
    Intersected with the right-padding guard
    `M_bi = (valid(q) & valid(k) & M_raw) | (~valid(q) & (q == k))` so padded rows never NaN.
    Returns a boolean mask (`True` = attend) or an additive float mask (`0` / `finfo.min`).
    """
    bsz, seq_len = token_to_cand.shape
    device = token_to_cand.device
    pos = torch.arange(seq_len, device=device)
    q_idx = pos.view(1, seq_len, 1)
    k_idx = pos.view(1, 1, seq_len)

    is_cand = token_to_cand >= 0  # [B, L]
    has_cand = is_cand.any(dim=1)  # [B]
    first_cand = torch.argmax(is_cand.to(torch.int64), dim=1)  # [B] (0 if no candidates)
    q_pre_end = torch.where(has_cand, first_cand, query_starts.to(first_cand.dtype))
    qpe = q_pre_end.view(bsz, 1, 1)
    qst = query_starts.view(bsz, 1, 1).to(qpe.dtype)

    causal = k_idx <= q_idx  # [1, L, L]
    in_cand_zone = (q_idx >= qpe) & (q_idx < qst)  # [B, L, 1]
    allowed = torch.where(in_cand_zone, k_idx < qst, causal)  # [B, L, L]

    if attention_mask_2d is not None:
        valid = attention_mask_2d > 0
        vq = valid.view(bsz, seq_len, 1)
        vk = valid.view(bsz, 1, seq_len)
        eye = (q_idx == k_idx)
        allowed = (allowed & vq & vk) | ((~vq) & eye)

    allowed = allowed.unsqueeze(1)  # [B, 1, L, L]
    if as_bool:
        return allowed
    min_val = torch.finfo(dtype).min
    out = torch.zeros((bsz, 1, seq_len, seq_len), device=device, dtype=dtype)
    return out.masked_fill(~allowed, min_val)


_LEAF_COMPILED_FLEX_ATTN: Optional[Callable[..., Any]] = None


def _get_leaf_compiled_flex_attention() -> Optional[Callable[..., Any]]:
    """Return leaf-only `torch.compile(flex_attention, dynamic=True)` (never compiling GDN layers)."""
    global _LEAF_COMPILED_FLEX_ATTN
    if _LEAF_COMPILED_FLEX_ATTN is not None:
        return _LEAF_COMPILED_FLEX_ATTN
    try:
        from torch.nn.attention.flex_attention import flex_attention

        _LEAF_COMPILED_FLEX_ATTN = torch.compile(flex_attention, dynamic=True)
        return _LEAF_COMPILED_FLEX_ATTN
    except Exception:
        return None


def build_cand_bi_attention_mapping(
    token_to_cand: torch.Tensor,
    query_starts: torch.Tensor,
    attention_mask_2d: Optional[torch.Tensor],
    dtype: torch.dtype,
    attn_implementation: str = "sdpa",
    use_flex: bool = False,
    pass_mask_directly: bool = False,
) -> Dict[str, Any]:
    """`{"full_attention": M_bi 4D or BlockMask, "linear_attention": 2D [B, L] or None}` for `Qwen3_5TextModel`.

    FullAttn layers receive the 4D `M_bi` (boolean for SDPA, or leaf-only `flex_attention` `BlockMask`
    when `use_flex=True` on CUDA, additive otherwise); GatedDeltaNet layers keep receiving the
    standard 2D valid mask (or `None` when unpadded) so they remain causal/recurrent without shape errors.
    """
    full_mask: Any = None
    if use_flex and token_to_cand.is_cuda and (not pass_mask_directly) and (not torch.compiler.is_compiling()):
        try:
            from torch.nn.attention.flex_attention import create_block_mask

            bsz, seq_len = token_to_cand.shape
            is_cand = token_to_cand >= 0
            has_cand = is_cand.any(dim=1)
            first_cand = torch.argmax(is_cand.to(torch.int64), dim=1)
            q_pre_end = torch.where(has_cand, first_cand, query_starts.to(first_cand.dtype))
            qst = query_starts.to(q_pre_end.dtype)
            am2d = attention_mask_2d

            def _bi_mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor):
                qpe_b = q_pre_end[b]
                qst_b = qst[b]
                in_cand = (q_idx >= qpe_b) & (q_idx < qst_b)
                raw = torch.where(in_cand, kv_idx < qst_b, kv_idx <= q_idx)
                if am2d is not None:
                    vq = am2d[b, q_idx] > 0
                    vk = am2d[b, kv_idx] > 0
                    return (raw & vq & vk) | ((~vq) & (q_idx == kv_idx))
                return raw

            full_mask = create_block_mask(
                _bi_mask_mod, B=bsz, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=token_to_cand.device
            )
        except Exception:
            full_mask = None

    if full_mask is None:
        use_bool = str(attn_implementation) == "sdpa"
        full_mask = build_cand_bi_4d_mask(
            token_to_cand=token_to_cand,
            query_starts=query_starts,
            attention_mask_2d=attention_mask_2d,
            as_bool=use_bool,
            dtype=dtype,
        )

    if pass_mask_directly:
        lin_mask = attention_mask_2d
    elif attention_mask_2d is not None and bool((attention_mask_2d == 0).any()):
        lin_mask = attention_mask_2d
    else:
        lin_mask = None
    return {"full_attention": full_mask, "linear_attention": lin_mask}


@dataclass
class TailAttentionCollector:
    """Installs differentiable `O(L)` tail-attention capture across all Qwen3.5 FullAttn layers.

    Uses pre-allocated slot list (`captured[slot_idx]`) for clean autograd graphs and
    `torch.compile` / `CUDAGraph` compatibility.
    """

    full_layer_indices: List[int]
    num_attention_heads: int
    head_dim: int
    num_key_value_groups: int = 1
    scaling: float = 0.0625
    active: bool = False
    tail_positions: Optional[torch.Tensor] = None
    attention_mask_2d: Optional[torch.Tensor] = None
    captured: List[Optional[torch.Tensor]] = field(default_factory=list)
    # Scry V2: optional capture of post-norm, post-RoPE (Q, K) for selected FullAttn slots
    # (e.g. the final 2 FullAttn layers feeding Head-1B cross-candidate link features). Empty in v1.
    capture_qk_slots: Tuple[int, ...] = ()
    captured_qk: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    _orig_forwards: Dict[int, Callable[..., Any]] = field(default_factory=dict, repr=False)
    _modules: Dict[int, Qwen3_5Attention] = field(default_factory=dict, repr=False)

    @property
    def num_full_layers(self) -> int:
        return len(self.full_layer_indices)

    @property
    def total_heads(self) -> int:
        return len(self.full_layer_indices) * self.num_attention_heads

    @classmethod
    def attach(cls, model: nn.Module) -> "TailAttentionCollector":
        """Attach wrapped forwards onto every FullAttn layer in `model`."""
        full_layers = discover_qwen35_full_attn_layers(model)
        first_attn = full_layers[0][1]
        num_heads = int(first_attn.config.num_attention_heads)
        head_dim = int(first_attn.head_dim)
        collector = cls(
            full_layer_indices=[idx for idx, _ in full_layers],
            num_attention_heads=num_heads,
            head_dim=head_dim,
            num_key_value_groups=int(first_attn.num_key_value_groups),
            scaling=float(first_attn.scaling),
            captured=[None] * len(full_layers),
        )

        for slot_idx, (layer_idx, attn_mod) in enumerate(full_layers):
            collector._modules[layer_idx] = attn_mod
            collector._orig_forwards[layer_idx] = attn_mod.forward
            attn_mod.forward = types.MethodType(
                cls._make_wrapped_forward(collector, slot_idx),
                attn_mod,
            )
        return collector

    @staticmethod
    def _make_wrapped_forward(collector: "TailAttentionCollector", slot_idx: int) -> Callable[..., Any]:
        def _wrapped_forward(
            self_attn: Qwen3_5Attention,
            hidden_states: torch.Tensor,
            position_embeddings: Tuple[torch.Tensor, torch.Tensor],
            attention_mask: Optional[torch.Tensor],
            cache: Any = None,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            input_shape = hidden_states.shape[:-1]
            hidden_shape = (*input_shape, -1, self_attn.head_dim)

            query_states, gate = torch.chunk(
                self_attn.q_proj(hidden_states).view(*input_shape, -1, self_attn.head_dim * 2),
                2,
                dim=-1,
            )
            gate = gate.reshape(*input_shape, -1)

            query_states = self_attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
            key_states = self_attn.k_norm(self_attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
            value_states = self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

            if cache is None and "past_key_values" in kwargs:
                cache = kwargs.pop("past_key_values")
            if cache is not None:
                key_states, value_states = cache.update(
                    key_states, value_states, self_attn.layer_idx, kwargs=kwargs
                )

            if collector.active and collector.tail_positions is not None:
                collector.captured[slot_idx] = compute_tail_attention_from_qk(
                    query_states=query_states,
                    key_states=key_states,
                    num_key_value_groups=self_attn.num_key_value_groups,
                    scaling=self_attn.scaling,
                    tail_positions=collector.tail_positions,
                    attention_mask_2d=collector.attention_mask_2d,
                )
                if slot_idx in collector.capture_qk_slots:
                    collector.captured_qk[slot_idx] = (query_states, key_states)

            is_block_mask = type(attention_mask).__name__ == "BlockMask"
            if is_block_mask:
                if torch.compiler.is_compiling():
                    from torch.nn.attention.flex_attention import flex_attention as flex_fn
                else:
                    flex_fn = _get_leaf_compiled_flex_attention()
                if flex_fn is not None:
                    attn_out_4d = flex_fn(
                        query_states,
                        key_states,
                        value_states,
                        block_mask=attention_mask,
                        scale=self_attn.scaling,
                        enable_gqa=(self_attn.num_key_value_groups > 1),
                    )
                    attn_output = attn_out_4d.transpose(1, 2)
                    attn_weights = None
                else:
                    raise RuntimeError("BlockMask passed to FullAttn but flex_attention unavailable")
            else:
                attention_interface: Callable[..., Any] = ALL_ATTENTION_FUNCTIONS.get_interface(
                    self_attn.config._attn_implementation, eager_attention_forward
                )
                attn_output, attn_weights = attention_interface(
                    self_attn,
                    query_states,
                    key_states,
                    value_states,
                    attention_mask,
                    dropout=0.0 if not self_attn.training else self_attn.attention_dropout,
                    scaling=self_attn.scaling,
                    **kwargs,
                )

            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            attn_output = self_attn.o_proj(attn_output)
            return attn_output, attn_weights

        return _wrapped_forward

    def begin(
        self,
        tail_positions: torch.Tensor,
        attention_mask_2d: Optional[torch.Tensor] = None,
    ) -> None:
        self.tail_positions = tail_positions
        self.attention_mask_2d = attention_mask_2d
        self.captured = [None] * len(self.full_layer_indices)
        self.captured_qk = {}
        self.active = True

    def pop_captured_qk(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """Return captured `(Q [B, H_q, L, D], K [B, H_kv, L, D])` for `capture_qk_slots` (in slot order)."""
        out: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for slot in self.capture_qk_slots:
            if slot not in self.captured_qk:
                raise RuntimeError(f"FullAttn slot {slot} did not record (Q, K) for Head-1B link features")
            out.append(self.captured_qk[slot])
        self.captured_qk = {}
        return out

    def finish(self) -> List[torch.Tensor]:
        self.active = False
        self.tail_positions = None
        self.attention_mask_2d = None
        out: List[torch.Tensor] = []
        for idx, t in zip(self.full_layer_indices, self.captured):
            if t is None:
                raise RuntimeError(f"FullAttn layer {idx} did not record tail attention")
            out.append(t)
        self.captured = [None] * len(self.full_layer_indices)
        return out

    def detach(self) -> None:
        """Restore original `Qwen3_5Attention.forward` methods."""
        self.active = False
        for layer_idx, orig_fn in self._orig_forwards.items():
            self._modules[layer_idx].forward = orig_fn
        self._orig_forwards.clear()
        self._modules.clear()
