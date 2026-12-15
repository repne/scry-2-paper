"""ScryModel: Zero-decode multi-hop open-corpus controller on Qwen3.5 (0.8B / 4B)."""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scry.config import resolve_model_id
from scry.models.decoders import (
    ADA_CFG,
    GLR_BM25,
    decode_glr_spans_per_candidate,
    extract_adasparse_kept,
)
from scry.models.heads import ScryHeadOutputs, ScryHeads, select_dynamic_k
from scry.models.set_head import (
    SET_MAX_SIZE,
    SET_TOP_M,
    LinkSetHead,
    SetHeadOutputs,
)
from scry.models.tail_attention import (
    TailAttentionCollector,
    build_block_diag_attention_mapping,
    build_cand_bi_attention_mapping,
    ensure_qwen35_cpu_fallback,
    get_qwen35_text_backbone,
    renormalize_tail_attention,
)
from scry.models.tokens import (
    SENTINEL_ID_LIST,
    TAIL_IDX_SUFF,
    VALID_ORDER_MODES,
    ScryInputPacker,
    collate_packed_pools,
    initialize_sentinel_embeddings,
)


VALID_BRIDGE_ANCHOR_MODES: Tuple[str, ...] = ("dynamic", "top4")
VALID_CALIBRATION_PROFILES: Tuple[str, ...] = ("auto", "default", "mixed_1hop", "single_hop")


def _is_offline_env() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in ("1", "true", "True")
    )


@dataclass
class ScryConfig:
    """Configuration for `ScryModel` (config-driven across Qwen3.5-0.8B and Qwen3.5-4B)."""

    model_id: str = "Qwen/Qwen3.5-0.8B"
    order_mode: str = "standard"
    ablation_1a_layer_staged: bool = False
    top_m: int = 8
    pool_tau: float = 1.0
    suff_hidden_dim: int = 256
    suff_dropout: float = 0.1
    max_cand_tokens: int = 256
    max_query_tokens: int = 128
    attn_implementation: str = "sdpa"
    sentinel_ids: Tuple[int, ...] = SENTINEL_ID_LIST
    min_dynamic_k: int = 2
    max_dynamic_k: int = 4
    # Scry V2 optional upgrades (all default OFF for 100% v1 backward compatibility).
    use_set_head: bool = False
    set_top_m: int = SET_TOP_M
    set_max_size: int = SET_MAX_SIZE
    set_link_tokens: int = 8
    set_d_model: int = 256
    set_n_heads: int = 4
    set_n_layers: int = 2
    use_rank_emb: bool = False
    max_rank_slots: int = 64
    cand_bi_use_flex: bool = False
    selective_gdn_mlp_ckpt: bool = False
    # Head-3 bridge/span anchor scope: "dynamic" (v1 SDK default) or "top4" (open-corpus frontier).
    bridge_anchor_mode: str = "dynamic"

    def __post_init__(self) -> None:
        if self.order_mode not in VALID_ORDER_MODES:
            raise ValueError(
                f"Invalid order_mode={self.order_mode!r}; expected one of {VALID_ORDER_MODES}"
            )
        if self.bridge_anchor_mode not in VALID_BRIDGE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid bridge_anchor_mode={self.bridge_anchor_mode!r}; "
                f"expected one of {VALID_BRIDGE_ANCHOR_MODES}"
            )
        self.sentinel_ids = tuple(int(x) for x in self.sentinel_ids)


class ScryModel(nn.Module):
    """End-to-end differentiable zero-decode multi-hop controller wrapping Qwen3.5."""

    DEFAULT_COMPILE_BUCKETS: Tuple[int, ...] = (512, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192)

    def __init__(
        self,
        backbone_lm: nn.Module,
        tokenizer: Any,
        config: ScryConfig,
        init_sentinels: bool = True,
    ) -> None:
        super().__init__()
        ensure_qwen35_cpu_fallback()
        self.config = config
        self.name = f"scry_{Path(config.model_id).name}_{config.order_mode}"
        self.tokenizer = tokenizer
        self.lm = backbone_lm
        self.backbone = get_qwen35_text_backbone(backbone_lm)

        # Explicitly keep full-backbone gradient checkpointing OFF (selective GDN-MLP checkpointing is opt-in below).
        if hasattr(self.lm, "activation_checkpointing_disable"):
            self.lm.activation_checkpointing_disable()
        elif hasattr(self.lm, "gradient_checkpointing_disable"):
            self.lm.gradient_checkpointing_disable()
        if hasattr(self.backbone, "gradient_checkpointing"):
            self.backbone.gradient_checkpointing = False
        if hasattr(self.lm, "config"):
            self.lm.config.use_cache = False

        # Bind 4 zero-resize sentinel tokens in unused high vocab IDs.
        if init_sentinels:
            sentinel_ids = initialize_sentinel_embeddings(
                self.lm, tokenizer, sentinel_ids=config.sentinel_ids
            )
        else:
            sentinel_ids = tuple(int(x) for x in config.sentinel_ids)
        self.config.sentinel_ids = sentinel_ids

        # Attach config-driven differentiable O(L) tail-attention collector.
        self.collector = TailAttentionCollector.attach(self.lm)

        text_cfg = getattr(self.backbone, "config", None) or getattr(self.lm.config, "text_config", self.lm.config)
        self.hidden_size = int(text_cfg.hidden_size)
        self.vocab_size = int(text_cfg.vocab_size)

        self.heads = ScryHeads(
            hidden_size=self.hidden_size,
            num_full_layers=self.collector.num_full_layers,
            num_heads_per_layer=self.collector.num_attention_heads,
            top_m=config.top_m,
            pool_tau=config.pool_tau,
            suff_hidden_dim=config.suff_hidden_dim,
            suff_dropout=config.suff_dropout,
            ablation_1a_layer_staged=config.ablation_1a_layer_staged,
        )

        # Scry V2 Upgrade 2: link-driven M=8 (162-subset) Head 1B + stop-gradient Head 1C.
        self.set_head: Optional[LinkSetHead] = None
        if config.use_set_head:
            n_full = self.collector.num_full_layers
            link_slots = tuple(range(max(0, n_full - 2), n_full))
            self.collector.capture_qk_slots = link_slots
            self.set_head = LinkSetHead(
                hidden_size=self.hidden_size,
                num_link_layers=len(link_slots),
                num_q_heads=self.collector.num_attention_heads,
                m=config.set_top_m,
                max_size=config.set_max_size,
                link_tokens=config.set_link_tokens,
                d_set=config.set_d_model,
                n_set_heads=config.set_n_heads,
                n_set_layers=config.set_n_layers,
            )

        # Optional candidate rank-slot embedding (disabled by default under shuffled training).
        self.rank_emb: Optional[nn.Embedding] = None
        if config.use_rank_emb:
            self.rank_emb = nn.Embedding(int(config.max_rank_slots), self.hidden_size)
            nn.init.zeros_(self.rank_emb.weight)

        # Selective activation checkpointing on GDN MLPs only
        # (keeping all FullAttn layers uncheckpointed for exact tail-attention & link autograd).
        if config.selective_gdn_mlp_ckpt:
            self._enable_selective_gdn_mlp_checkpointing()

        self.packer = ScryInputPacker(
            tokenizer=tokenizer,
            sentinel_ids=self.config.sentinel_ids,
            order_mode=config.order_mode,
            max_cand_tokens=config.max_cand_tokens,
            max_query_tokens=config.max_query_tokens,
        )

        # Optional compiled / CUDAGraph-bucketed inference cores keyed strictly by batch size
        # (`bs=1` fast mode vs `bs=2` --bidir-ensemble order-invariant mode) to avoid CUDAGraph collisions.
        self.bidir_ensemble: bool = False
        self.calibration_profiles: Optional[Dict[str, Any]] = None
        self._compiled_cores: Dict[int, Any] = {}
        self._compile_buckets: Tuple[int, ...] = self.DEFAULT_COMPILE_BUCKETS
        self._compile_mode: Optional[str] = None

    @staticmethod
    def _load_calibration_profiles_json(ckpt_dir: Path) -> Optional[Dict[str, Any]]:
        cp_path = Path(ckpt_dir) / "calibration_profiles.json"
        if not cp_path.is_file():
            return None
        return json.loads(cp_path.read_text(encoding="utf-8"))

    def resolve_calibration_profile(self, calibration_profile: str = "default") -> Dict[str, Any]:
        """Resolve non-mutating runtime calibration overrides across Heads 1A, 1B, and 2."""
        req = str(calibration_profile)
        if req not in VALID_CALIBRATION_PROFILES:
            raise ValueError(
                f"Unknown calibration_profile={req!r}; expected one of {VALID_CALIBRATION_PROFILES}"
            )
        profiles = self.calibration_profiles or {}
        eff = "mixed_1hop" if (req == "auto" and "mixed_1hop" in profiles) else ("default" if req == "auto" else req)
        entry = profiles.get(eff) if isinstance(profiles.get(eff), dict) else None
        if eff == "default" or entry is None:
            return {
                "profile": eff,
                "set_temperature": None,
                "set_card_bias": None,
                "set_decode_utility": "bayes_f1",
                "tau_sel": None,
                "min_dynamic_k": int(self.config.min_dynamic_k),
                "max_dynamic_k": int(self.config.max_dynamic_k),
                "suff_temperature": None,
                "suff_bias": None,
                "tau_stop": None,
            }
        t_set = entry.get("set_temperature", entry.get("t_set"))
        cb = entry.get("set_card_bias")
        tau_sel = entry.get("tau_f1_1_4", entry.get("tau_sel"))
        return {
            "profile": eff,
            "set_temperature": float(t_set) if t_set is not None else None,
            "set_card_bias": [float(x) for x in cb] if cb is not None else None,
            "set_decode_utility": str(entry.get("set_decode_utility") or "bayes_f1"),
            "tau_sel": float(tau_sel) if tau_sel is not None else None,
            "min_dynamic_k": int(entry.get("min_dynamic_k", self.config.min_dynamic_k)),
            "max_dynamic_k": int(entry.get("max_dynamic_k", self.config.max_dynamic_k)),
            "suff_temperature": (
                float(entry["suff_temperature"]) if entry.get("suff_temperature") is not None else None
            ),
            "suff_bias": float(entry["suff_bias"]) if entry.get("suff_bias") is not None else None,
            "tau_stop": float(entry["tau_stop"]) if entry.get("tau_stop") is not None else None,
        }

    @property
    def _compiled_core(self) -> Optional[Any]:
        """Backward-compatible alias returning the compiled `bs=1` core when enabled."""
        return self._compiled_cores.get(1)

    @property
    def tau_sel(self) -> float:
        return float(self.heads.tau_sel.detach().cpu().item())

    @property
    def tau_stop(self) -> float:
        return float(self.heads.tau_stop.detach().cpu().item())

    @property
    def set_temperature(self) -> float:
        if self.set_head is None:
            return 1.0
        return float(self.set_head.set_temperature.detach().cpu().item())

    @property
    def set_card_bias(self) -> List[float]:
        if self.set_head is None:
            return [0.0, 0.0, 0.0, 0.0]
        return [float(x) for x in self.set_head.set_card_bias.detach().float().cpu().tolist()]

    @classmethod
    def from_pretrained(
        cls,
        config: ScryConfig | str | Path,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device | str] = None,
        local_files_only: Optional[bool] = None,
    ) -> "ScryModel":
        """Load a pretrained Qwen3.5 backbone (`ScryConfig`) OR a saved Scry checkpoint directory."""
        if isinstance(config, (str, Path)):
            p = Path(config)
            if (p / "scry_config.json").is_file():
                return cls.from_checkpoint(
                    p,
                    dtype=dtype,
                    device=device,
                    local_files_only=True if local_files_only is None else bool(local_files_only),
                )
            if (p / "final" / "scry_config.json").is_file():
                return cls.from_checkpoint(
                    p / "final",
                    dtype=dtype,
                    device=device,
                    local_files_only=True if local_files_only is None else bool(local_files_only),
                )
            config = ScryConfig(model_id=str(config))

        from transformers import AutoModelForCausalLM, AutoTokenizer

        offline = _is_offline_env() if local_files_only is None else bool(local_files_only)
        resolved_model_id = resolve_model_id(config.model_id)
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_model_id,
            trust_remote_code=True,
            local_files_only=offline,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        attn_impl = config.attn_implementation
        if config.order_mode in ("block_diag_flex", "cand_bi_fullattn") and attn_impl == "flash_attention_2":
            attn_impl = "sdpa"

        lm = AutoModelForCausalLM.from_pretrained(
            resolved_model_id,
            dtype=dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
            local_files_only=offline,
        )
        model = cls(lm, tokenizer, config, init_sentinels=True)
        if device is not None:
            model = model.to(device)
        return model

    @property
    def pad_token_id(self) -> int:
        pid = getattr(self.tokenizer, "pad_token_id", None)
        if pid is None:
            pid = getattr(self.tokenizer, "eos_token_id", 0)
        return int(pid or 0)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    @property
    def backbone_dtype(self) -> torch.dtype:
        return next(self.backbone.parameters()).dtype

    def _enable_selective_gdn_mlp_checkpointing(self) -> int:
        """Checkpoint ONLY GDN (`linear_attention`) MLP blocks during training; FullAttn stays uncheckpointed."""
        import types
        from torch.utils.checkpoint import checkpoint as _torch_ckpt

        n_wrapped = 0
        for layer in getattr(self.backbone, "layers", []):
            is_gdn = hasattr(layer, "linear_attn") and (not hasattr(layer, "self_attn"))
            if is_gdn and hasattr(layer, "mlp") and not getattr(layer.mlp, "_scry_ckpt_wrapped", False):
                orig_fwd = layer.mlp.forward

                def _make_ckpt_fwd(fn):
                    def _wrapped(mlp_self, x):
                        if mlp_self.training and torch.is_grad_enabled() and x.requires_grad:
                            return _torch_ckpt(fn, x, use_reentrant=False)
                        return fn(x)
                    return _wrapped

                layer.mlp.forward = types.MethodType(_make_ckpt_fwd(orig_fwd), layer.mlp)
                layer.mlp._scry_ckpt_wrapped = True
                n_wrapped += 1
        return n_wrapped

    def _run_backbone_core(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        tail_positions: torch.Tensor,
        cand_token_mask: torch.Tensor,
        token_to_cand: Optional[torch.Tensor] = None,
        query_starts: Optional[torch.Tensor] = None,
        order_mode: Optional[str] = None,
        pass_mask_directly: bool = False,
        return_v2_extras: bool = False,
    ) -> Any:
        """Run Qwen3.5 text backbone once and return `(r, h_suff, attn_tail_layers)` (+ V2 extras if requested)."""
        mode = order_mode or self.config.order_mode
        if mode == "block_diag_flex":
            if token_to_cand is None or query_starts is None:
                raise ValueError("block_diag_flex requires token_to_cand and query_starts")
            model_attn_mask: Any = build_block_diag_attention_mapping(
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                attention_mask_2d=attention_mask,
                dtype=self.backbone_dtype,
                attn_implementation=self.config.attn_implementation,
            )
        elif mode == "cand_bi_fullattn":
            if token_to_cand is None or query_starts is None:
                raise ValueError("cand_bi_fullattn requires token_to_cand and query_starts")
            model_attn_mask = build_cand_bi_attention_mapping(
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                attention_mask_2d=attention_mask,
                dtype=self.backbone_dtype,
                attn_implementation=self.config.attn_implementation,
                use_flex=bool(self.config.cand_bi_use_flex),
                pass_mask_directly=pass_mask_directly,
            )
        elif pass_mask_directly:
            # Dynamo / CUDAGraph safe path: pass 2D mask directly with zero `.item()` sync.
            model_attn_mask = attention_mask
        else:
            # Eager path: pass 2D mask only when padding exists.
            if attention_mask is not None and bool((attention_mask == 0).any()):
                model_attn_mask = attention_mask
            else:
                model_attn_mask = None

        bb_kwargs: Dict[str, Any] = {
            "attention_mask": model_attn_mask,
            "use_cache": False,
            "return_dict": True,
        }
        if self.rank_emb is not None and token_to_cand is not None:
            embeds = self.backbone.embed_tokens(input_ids)
            is_c = token_to_cand >= 0
            r_idx = token_to_cand.clamp(min=0, max=int(self.rank_emb.num_embeddings) - 1)
            r_add = self.rank_emb(r_idx).to(dtype=embeds.dtype) * is_c.unsqueeze(-1).to(dtype=embeds.dtype)
            bb_kwargs["inputs_embeds"] = embeds + r_add
        else:
            bb_kwargs["input_ids"] = input_ids

        self.collector.begin(tail_positions=tail_positions, attention_mask_2d=attention_mask)
        try:
            outputs = self.backbone(**bb_kwargs)
            attn_tail_layers = self.collector.finish()
            qk_layers = self.collector.pop_captured_qk() if self.collector.capture_qk_slots else []
        except Exception:
            self.collector.active = False
            self.collector.captured_qk = {}
            raise

        last_hidden = outputs.last_hidden_state  # [B, L, D]
        bsz = last_hidden.shape[0]
        suff_pos = tail_positions[:, TAIL_IDX_SUFF]  # [B]
        batch_idx = torch.arange(bsz, device=last_hidden.device)
        h_suff = last_hidden[batch_idx, suff_pos, :]  # [B, D]

        r, _ = renormalize_tail_attention(attn_tail_layers, cand_token_mask)
        if return_v2_extras:
            return r, h_suff, attn_tail_layers, last_hidden, qk_layers
        return r, h_suff, attn_tail_layers

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cand_token_mask: torch.Tensor,
        tail_positions: torch.Tensor,
        cand_spans: Sequence[Sequence[Tuple[int, int]]],
        cand_valid_mask: torch.Tensor,
        token_to_cand: Optional[torch.Tensor] = None,
        query_starts: Optional[torch.Tensor] = None,
        gold_mask: Optional[torch.Tensor] = None,
        gold_hop_orders: Optional[Sequence[Sequence[int]]] = None,
        sufficient: Optional[torch.Tensor] = None,
        bridge_token_labels: Optional[torch.Tensor] = None,
        has_bridge_span: Optional[torch.Tensor] = None,
        order_mode: Optional[str] = None,
        return_attn_tail: bool = False,
        loss_kwargs: Optional[Dict[str, Any]] = None,
        set_loss_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Full differentiable forward pass computing all heads (v1 + optional V2 Head 1B/1C) and loss."""
        need_v2 = self.set_head is not None
        if need_v2:
            r, h_suff, attn_tail_layers, last_hidden, qk_layers = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                order_mode=order_mode,
                return_v2_extras=True,
            )
        else:
            r, h_suff, attn_tail_layers = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                order_mode=order_mode,
            )
            last_hidden, qk_layers = None, []

        head_out: ScryHeadOutputs = self.heads(
            r=r,
            h_suff=h_suff,
            cand_token_mask=cand_token_mask,
            cand_spans=cand_spans,
            cand_valid_mask=cand_valid_mask,
        )

        result: Dict[str, Any] = {
            "r": r,
            "h_suff": h_suff,
            "s_t": head_out.s_t,
            "cand_scores": head_out.cand_scores,
            "member_logits": head_out.member_logits,
            "member_probs": head_out.member_probs,
            "suff_logits": head_out.suff_logits,
            "suff_probs": head_out.suff_probs,
            "span_logits": head_out.span_logits,
            "per_head_entropy": head_out.per_head_entropy,
            "per_head_top2_mass": head_out.per_head_top2_mass,
            "sorted_top6_scores": head_out.sorted_top6_scores,
            "head_outputs": head_out,
        }
        if return_attn_tail:
            result["attn_tail_layers"] = attn_tail_layers

        set_out: Optional[SetHeadOutputs] = None
        if self.set_head is not None:
            if token_to_cand is None:
                raise ValueError("use_set_head=True requires token_to_cand")
            set_out = self.set_head(
                h_last=last_hidden,
                h_suff=h_suff,
                s_t=head_out.s_t,
                cand_scores=head_out.cand_scores,
                cand_valid_mask=cand_valid_mask,
                token_to_cand=token_to_cand,
                qk_layers=qk_layers,
                num_key_value_groups=self.collector.num_key_value_groups,
                scaling=self.collector.scaling,
            )
            result["set_outputs"] = set_out
            result["subset_logits"] = set_out.subset_logits
            result["count_logits"] = set_out.count_logits

        if gold_mask is not None:
            bsz = input_ids.shape[0]
            if sufficient is None:
                sufficient = torch.full((bsz,), -1.0, device=input_ids.device, dtype=torch.float32)
            if bridge_token_labels is None:
                bridge_token_labels = torch.zeros_like(cand_token_mask, dtype=torch.float32)
            if has_bridge_span is None:
                has_bridge_span = torch.zeros((bsz,), device=input_ids.device, dtype=torch.bool)
            losses = self.heads.compute_losses(
                outputs=head_out,
                gold_mask=gold_mask,
                cand_valid_mask=cand_valid_mask,
                sufficient=sufficient,
                cand_token_mask=cand_token_mask,
                bridge_token_labels=bridge_token_labels,
                has_bridge_span=has_bridge_span,
                gold_hop_orders=gold_hop_orders,
                **(loss_kwargs or {}),
            )
            result.update(losses)
            if self.set_head is not None and set_out is not None:
                skw = dict(set_loss_kwargs or {})
                w_1b = float(skw.pop("head1b_weight", 1.0))
                w_1c = float(skw.pop("head1c_weight", 1.0))
                set_losses = self.set_head.compute_losses(
                    out=set_out,
                    gold_mask=gold_mask,
                    sufficient=sufficient,
                    **skw,
                )
                result.update(set_losses)
                result["loss"] = (
                    result["loss"] + w_1b * set_losses["loss_head1b"] + w_1c * set_losses["loss_head1c"]
                )
        return result

    def _make_compiled_core(self, mode: str) -> Any:
        """Create an isolated `torch.compile` callable for a single fixed batch size."""
        need_v2 = self.set_head is not None
        if self.config.order_mode in ("block_diag_flex", "cand_bi_fullattn"):
            order_mode_fixed = self.config.order_mode

            def _static_core_structured(
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                tail_positions: torch.Tensor,
                cand_token_mask: torch.Tensor,
                token_to_cand: torch.Tensor,
                query_starts: torch.Tensor,
            ) -> Tuple[torch.Tensor, ...]:
                if need_v2:
                    r, h_suff, _, last_hidden, qk_layers = self._run_backbone_core(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        tail_positions=tail_positions,
                        cand_token_mask=cand_token_mask,
                        token_to_cand=token_to_cand,
                        query_starts=query_starts,
                        order_mode=order_mode_fixed,
                        pass_mask_directly=True,
                        return_v2_extras=True,
                    )
                    flat_qk = [t for pair in qk_layers for t in pair]
                    return (r, h_suff, last_hidden, *flat_qk)
                r, h_suff, _ = self._run_backbone_core(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    tail_positions=tail_positions,
                    cand_token_mask=cand_token_mask,
                    token_to_cand=token_to_cand,
                    query_starts=query_starts,
                    order_mode=order_mode_fixed,
                    pass_mask_directly=True,
                )
                return (r, h_suff)

            return torch.compile(_static_core_structured, mode=mode)

        def _static_core(
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            tail_positions: torch.Tensor,
            cand_token_mask: torch.Tensor,
        ) -> Tuple[torch.Tensor, ...]:
            if need_v2:
                r, h_suff, _, last_hidden, qk_layers = self._run_backbone_core(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    tail_positions=tail_positions,
                    cand_token_mask=cand_token_mask,
                    order_mode=self.config.order_mode,
                    pass_mask_directly=True,
                    return_v2_extras=True,
                )
                flat_qk = [t for pair in qk_layers for t in pair]
                return (r, h_suff, last_hidden, *flat_qk)
            r, h_suff, _ = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                order_mode=self.config.order_mode,
                pass_mask_directly=True,
            )
            return (r, h_suff)

        return torch.compile(_static_core, mode=mode)

    def compile_for_inference(
        self,
        mode: str = "reduce-overhead",
        buckets: Sequence[int] = DEFAULT_COMPILE_BUCKETS,
        batch_sizes: Sequence[int] = (1, 2),
    ) -> "ScryModel":
        """Enable `torch.compile` / bucketed `CUDAGraph` execution with isolated pools per batch size.

        Raises Dynamo cache limits (`cache_size_limit >= 64`, `accumulated_cache_size_limit >= 256`)
        so hybrid GDN (`Long`) + FullAttn (`Bool`/`BFloat16`) masks across multiple length buckets
        never hit Dynamo's default recompile_limit=8 bailout.
        """
        self.eval()
        torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
        torch._dynamo.config.accumulated_cache_size_limit = max(
            256, int(torch._dynamo.config.accumulated_cache_size_limit)
        )
        self._compile_buckets = tuple(sorted(int(b) for b in buckets))
        self._compile_mode = str(mode)
        self._compiled_cores = {int(bsz): self._make_compiled_core(mode) for bsz in batch_sizes}
        return self

    @torch.inference_mode()
    def warmup_compiled_buckets(
        self,
        bucket_lengths: Sequence[int],
        batch_size: int = 1,
        n_iters: int = 3,
    ) -> None:
        """Pre-warm every static bucket shape (eager Triton compile + GC + CUDAGraph capture).

        Runs eager passes first and flushes GC before compiled stream capture so `fla` Triton
        `CompiledKernel.__del__` never calls `unload_module` mid-CUDA-graph-capture.
        """
        compiled_fn = self._compiled_cores.get(int(batch_size))
        if compiled_fn is None:
            return
        dev = self.device
        bsz = int(batch_size)
        sorted_buckets = sorted({max(16, int(b)) for b in bucket_lengths})

        # Build reusable dummy inputs per bucket once.
        needs_structured_mask = self.config.order_mode in ("block_diag_flex", "cand_bi_fullattn")
        bucket_inputs = []
        for blen in sorted_buckets:
            b_ids = torch.full((bsz, blen), self.pad_token_id, dtype=torch.long, device=dev)
            b_ids[:, : blen - 4] = 1
            b_ids[:, blen - 4 :] = torch.tensor(self.config.sentinel_ids, dtype=torch.long, device=dev)
            b_am = torch.ones((bsz, blen), dtype=torch.long, device=dev)
            b_tp = (
                torch.arange(blen - 4, blen, dtype=torch.long, device=dev)
                .unsqueeze(0)
                .expand(bsz, 4)
                .contiguous()
            )
            b_cm = torch.zeros((bsz, blen), dtype=torch.bool, device=dev)
            cand_start = 2 if (self.config.order_mode == "cand_bi_fullattn" and blen >= 16) else 0
            cand_end = max(cand_start + 1, blen - 12)
            b_cm[:, cand_start:cand_end] = True
            if needs_structured_mask:
                b_t2c = torch.full((bsz, blen), -1, dtype=torch.long, device=dev)
                b_t2c[:, cand_start:cand_end] = 0
                b_qst = torch.full((bsz,), cand_end, dtype=torch.long, device=dev)
                bucket_inputs.append((b_ids, b_am, b_tp, b_cm, b_t2c, b_qst))
            else:
                bucket_inputs.append((b_ids, b_am, b_tp, b_cm))

        # 1. Eager pre-warmup: compiles & caches all `fla` / `causal_conv1d` Triton kernels outside capture.
        need_v2 = self.set_head is not None
        for inp in bucket_inputs:
            if needs_structured_mask:
                b_ids, b_am, b_tp, b_cm, b_t2c, b_qst = inp
                self._run_backbone_core(
                    b_ids, b_am, b_tp, b_cm,
                    token_to_cand=b_t2c, query_starts=b_qst,
                    order_mode=self.config.order_mode, pass_mask_directly=True,
                    return_v2_extras=need_v2,
                )
            else:
                b_ids, b_am, b_tp, b_cm = inp
                self._run_backbone_core(
                    b_ids, b_am, b_tp, b_cm,
                    order_mode=self.config.order_mode, pass_mask_directly=True,
                    return_v2_extras=need_v2,
                )
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

        # 2. Compiled capture with cyclic GC temporarily paused to prevent mid-capture unload_module.
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            for inp in bucket_inputs:
                for _ in range(max(1, int(n_iters))):
                    compiled_fn(*inp)
        finally:
            if gc_was_enabled:
                gc.enable()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)

    def disable_compiled_inference(self) -> None:
        self._compiled_cores.clear()
        self._compile_mode = None

    def _select_bucket_len(self, seq_len: int) -> int:
        for b in self._compile_buckets:
            if seq_len <= b:
                return b
        # Round up to next multiple of 512 beyond largest bucket.
        return ((seq_len + 511) // 512) * 512

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        use_compiled: bool = True,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bidir_ensemble: Optional[bool] = None,
        return_set_logits: bool = False,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        calibration_profile: str = "default",
    ) -> Dict[str, Any]:
        """Single zero-decode prefill controller API matching `scry/eval/` contract.

        When `bidir_ensemble=True` (or `self.bidir_ensemble=True`), packs forward (`C_1..C_K`)
        and reversed (`C_K..C_1`) sequences into ONE `bs=2` forward pass and averages per-candidate
        scores, sufficiency logits, and per-candidate token `span_logits` with exact reversal symmetry.
        """
        self.eval()
        prev_flex = bool(self.config.cand_bi_use_flex)
        if cand_bi_use_flex is not None:
            self.config.cand_bi_use_flex = bool(cand_bi_use_flex)
        try:
            return self._predict_pool_impl(
                question=question,
                candidates=candidates,
                bm25=bm25,
                use_compiled=use_compiled,
                ada_cfg=ada_cfg,
                glr_cfg=glr_cfg,
                bidir_ensemble=bidir_ensemble,
                return_set_logits=return_set_logits,
                decode_spans=decode_spans,
                bridge_anchor_mode=bridge_anchor_mode,
                calibration_profile=calibration_profile,
            )
        finally:
            self.config.cand_bi_use_flex = prev_flex

    def _empty_pool_prediction(
        self,
        *,
        decode_spans: bool = True,
        return_set_logits: bool = False,
    ) -> Dict[str, Any]:
        """Return a well-formed, NaN-free prediction dict when `candidates=[]`."""
        out_dict: Dict[str, Any] = {
            "scores": [],
            "probs": [],
            "selected_dynamic": [],
            "p_sufficient": 0.0,
            "suff_logit": -20.0,
            "stop_search": False,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": 0.0,
        }
        if decode_spans:
            out_dict["top4_cand_token_weights"] = {}
            out_dict["per_cand_token_scores"] = {}
        if self.set_head is not None:
            n_sub = len(self.set_head.tables.subsets)
            max_sz = int(self.set_head.max_size)
            m_slots = int(self.set_head.m)
            out_dict.update(
                {
                    "set_top_m_cands": [],
                    "set_selected_by_k": {},
                    "set_selected_f1": [],
                    "set_selected_f2": [],
                    "set_selected_map": [],
                    "set_expected_f1_best": 0.0,
                    "set_top_subsets": [],
                    "count_pred": None,
                    "count_selected": [],
                    "raw_subset_logits_162": [-1e4] * n_sub,
                    "subset_logits_162": [-1e4] * n_sub,
                    "top8_indices": [],
                    "count_logits": [0.0] * max_sz,
                    "set_temperature": float(self.set_temperature),
                    "set_card_bias": list(self.set_card_bias),
                }
            )
            if return_set_logits:
                out_dict["set_raw_subset_logits"] = torch.full((n_sub,), -1e4, dtype=torch.float32)
                out_dict["set_subset_logits"] = torch.full((n_sub,), -1e4, dtype=torch.float32)
                out_dict["set_subset_valid"] = torch.zeros((n_sub,), dtype=torch.bool)
                out_dict["set_pi"] = torch.zeros((m_slots,), dtype=torch.long)
                out_dict["set_slot_valid"] = torch.zeros((m_slots,), dtype=torch.bool)
        return out_dict

    def _predict_pool_impl(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        use_compiled: bool = True,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bidir_ensemble: Optional[bool] = None,
        return_set_logits: bool = False,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        calibration_profile: str = "default",
    ) -> Dict[str, Any]:
        cal = self.resolve_calibration_profile(calibration_profile)
        eff_anchor_mode = (
            self.config.bridge_anchor_mode if bridge_anchor_mode is None else str(bridge_anchor_mode)
        )
        if eff_anchor_mode not in VALID_BRIDGE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid bridge_anchor_mode={eff_anchor_mode!r}; expected one of {VALID_BRIDGE_ANCHOR_MODES}"
            )
        dev = self.device
        use_bidir = self.bidir_ensemble if bidir_ensemble is None else bool(bidir_ensemble)
        k_count = len(candidates)
        if k_count == 0:
            return self._empty_pool_prediction(decode_spans=decode_spans, return_set_logits=return_set_logits)

        if use_bidir and k_count >= 1:
            packed_fwd = self.packer.pack_inference(question, candidates, perm=list(range(k_count)))
            packed_rev = self.packer.pack_inference(
                question, candidates, perm=list(range(k_count - 1, -1, -1))
            )
            batch = collate_packed_pools([packed_fwd, packed_rev], pad_token_id=self.pad_token_id)
            packed = packed_fwd
            bsz = 2
        else:
            packed = self.packer.pack_inference(question, candidates)
            packed_rev = None
            batch = collate_packed_pools([packed], pad_token_id=self.pad_token_id)
            bsz = 1

        seq_len = int(batch["input_ids"].shape[1])
        input_ids = batch["input_ids"].to(dev)
        attention_mask = batch["attention_mask"].to(dev)
        cand_token_mask = batch["cand_token_mask"].to(dev)
        tail_positions = batch["tail_positions"].to(dev)
        cand_valid_mask = batch["cand_valid_mask"].to(dev)
        token_to_cand = batch["token_to_cand"].to(dev)
        query_starts = batch["query_starts"].to(dev)

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        compiled_fn = self._compiled_cores.get(bsz) if use_compiled else None
        last_hidden = None
        qk_layers: List[Tuple[torch.Tensor, torch.Tensor]] = []
        if compiled_fn is not None:
            bucket_len = self._select_bucket_len(seq_len)
            pad_n = bucket_len - seq_len
            if pad_n > 0:
                b_ids = F.pad(input_ids, (0, pad_n), value=self.pad_token_id)
                b_am = F.pad(attention_mask, (0, pad_n), value=0)
                b_cm = F.pad(cand_token_mask, (0, pad_n), value=False)
                b_t2c = F.pad(token_to_cand, (0, pad_n), value=-1)
            else:
                b_ids, b_am, b_cm, b_t2c = input_ids, attention_mask, cand_token_mask, token_to_cand

            if self.config.order_mode in ("block_diag_flex", "cand_bi_fullattn"):
                compiled_out = compiled_fn(
                    b_ids, b_am, tail_positions, b_cm, b_t2c, query_starts
                )
            else:
                compiled_out = compiled_fn(b_ids, b_am, tail_positions, b_cm)
            if self.set_head is not None:
                r_full, h_suff, last_hidden_full, *flat_qk = compiled_out
                r = r_full[:, :, :seq_len]
                last_hidden = last_hidden_full[:, :seq_len, :]
                qk_layers = [
                    (flat_qk[i][:, :, :seq_len, :], flat_qk[i + 1][:, :, :seq_len, :])
                    for i in range(0, len(flat_qk), 2)
                ]
            else:
                r_full, h_suff = compiled_out
                r = r_full[:, :, :seq_len]
        elif self.set_head is not None:
            r, h_suff, _, last_hidden, qk_layers = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                token_to_cand=token_to_cand,
                query_starts=query_starts,
                return_v2_extras=True,
            )
        else:
            r, h_suff, _ = self._run_backbone_core(
                input_ids=input_ids,
                attention_mask=attention_mask,
                tail_positions=tail_positions,
                cand_token_mask=cand_token_mask,
                token_to_cand=token_to_cand,
                query_starts=query_starts,
            )

        head_out = self.heads(
            r=r,
            h_suff=h_suff,
            cand_token_mask=cand_token_mask,
            cand_spans=batch["cand_spans"],
            cand_valid_mask=cand_valid_mask,
        )

        set_out: Optional[SetHeadOutputs] = None
        if use_bidir and bsz == 2:
            # Exact reversal-invariant aggregation across forward (row 0) & reversed (row 1).
            s_fwd = head_out.cand_scores[0, :k_count]
            s_rev = torch.flip(head_out.cand_scores[1, :k_count], dims=[0])
            cand_scores_avg = 0.5 * (s_fwd + s_rev)
            max_sc = (
                cand_scores_avg.max()
                if cand_scores_avg.numel() > 0
                else cand_scores_avg.new_tensor(0.0)
            )
            member_logits_avg = (
                self.heads.alpha_0 * cand_scores_avg
                + self.heads.alpha_1 * (cand_scores_avg - max_sc)
                + self.heads.beta_0
            )
            member_probs_avg = torch.sigmoid(member_logits_avg)

            suff_logit_t = 0.5 * (head_out.suff_logits[0] + head_out.suff_logits[1])
            temp = self.heads.suff_temperature.clamp(min=1e-3)
            p_suff_t = torch.sigmoid((suff_logit_t + self.heads.suff_bias) / temp)

            if self.set_head is not None and last_hidden is not None:
                # Align top-M original candidates identically across forward (row 0) and reversed (row 1)
                # so LinkSetHead's 162 subsets and CountHead logits average symmetrically.
                pi_fwd, slot_valid_1, _ = self.set_head.select_top_candidates(
                    cand_scores_avg.unsqueeze(0), cand_valid_mask[:1, :k_count]
                )
                pi_rev = torch.where(
                    slot_valid_1, (k_count - 1) - pi_fwd, torch.zeros_like(pi_fwd)
                )
                pi_both = torch.cat([pi_fwd, pi_rev], dim=0)
                slot_valid_both = torch.cat([slot_valid_1, slot_valid_1], dim=0)
                set_out_raw = self.set_head(
                    h_last=last_hidden,
                    h_suff=h_suff,
                    s_t=head_out.s_t,
                    cand_scores=head_out.cand_scores,
                    cand_valid_mask=cand_valid_mask,
                    token_to_cand=token_to_cand,
                    qk_layers=qk_layers,
                    num_key_value_groups=self.collector.num_key_value_groups,
                    scaling=self.collector.scaling,
                    pi=pi_both,
                    slot_valid=slot_valid_both,
                )
                raw_sub_avg = 0.5 * (set_out_raw.raw_subset_logits[:1] + set_out_raw.raw_subset_logits[1:2])
                sub_avg = 0.5 * (set_out_raw.subset_logits[:1] + set_out_raw.subset_logits[1:2])
                sub_valid = set_out_raw.subset_valid[:1] & set_out_raw.subset_valid[1:2]
                temp_set = self.set_head.set_temperature.clamp(min=1e-3)
                log_probs_avg = torch.log_softmax(sub_avg / temp_set, dim=-1)
                set_out = SetHeadOutputs(
                    pi=pi_fwd,
                    slot_valid=slot_valid_1,
                    raw_subset_logits=raw_sub_avg,
                    subset_logits=sub_avg,
                    subset_valid=sub_valid,
                    log_probs=log_probs_avg,
                    count_logits=0.5 * (set_out_raw.count_logits[:1] + set_out_raw.count_logits[1:2]),
                    link_features=0.5 * (set_out_raw.link_features[:1] + set_out_raw.link_features[1:2]),
                    sorted_top_scores=0.5 * (
                        set_out_raw.sorted_top_scores[:1] + set_out_raw.sorted_top_scores[1:2]
                    ),
                )

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            latency_ms = 1000.0 * (time.perf_counter() - t0)

            scores = [float(x) for x in cand_scores_avg.detach().cpu().tolist()]
            probs = [float(x) for x in member_probs_avg.detach().cpu().tolist()]
            p_suff = float(p_suff_t.detach().cpu().item())
            suff_logit = float(suff_logit_t.detach().cpu().item())
        else:
            if self.set_head is not None and last_hidden is not None:
                set_out = self.set_head(
                    h_last=last_hidden,
                    h_suff=h_suff,
                    s_t=head_out.s_t,
                    cand_scores=head_out.cand_scores,
                    cand_valid_mask=cand_valid_mask,
                    token_to_cand=token_to_cand,
                    qk_layers=qk_layers,
                    num_key_value_groups=self.collector.num_key_value_groups,
                    scaling=self.collector.scaling,
                )

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            latency_ms = 1000.0 * (time.perf_counter() - t0)

            scores = [float(x) for x in head_out.cand_scores[0].detach().cpu().tolist()]
            probs = [float(x) for x in head_out.member_probs[0].detach().cpu().tolist()]
            p_suff = float(head_out.suff_probs[0].detach().cpu().item())
            suff_logit = float(head_out.suff_logits[0].detach().cpu().item())

        tau_sel = (
            float(cal["tau_sel"])
            if cal["tau_sel"] is not None
            else float(self.heads.tau_sel.detach().cpu().item())
        )
        tau_stop = (
            float(cal["tau_stop"])
            if cal["tau_stop"] is not None
            else float(self.heads.tau_stop.detach().cpu().item())
        )
        if cal["suff_temperature"] is not None or cal["suff_bias"] is not None:
            st = (
                float(cal["suff_temperature"])
                if cal["suff_temperature"] is not None
                else float(self.heads.suff_temperature.detach().cpu().item())
            )
            sb = (
                float(cal["suff_bias"])
                if cal["suff_bias"] is not None
                else float(self.heads.suff_bias.detach().cpu().item())
            )
            z_s = max(-60.0, min(60.0, (suff_logit + sb) / max(st, 1e-6)))
            p_suff = float(1.0 / (1.0 + np.exp(-z_s)))
        stop_search = bool(p_suff >= tau_stop)

        selected_dynamic = select_dynamic_k(
            scores=scores,
            probs=probs,
            tau_sel=tau_sel,
            min_k=int(cal["min_dynamic_k"]),
            max_k=int(cal["max_dynamic_k"]),
        )

        out_dict: Dict[str, Any] = {
            "scores": scores,
            "probs": probs,
            "selected_dynamic": selected_dynamic,
            "p_sufficient": p_suff,
            "suff_logit": suff_logit,
            "stop_search": stop_search,
            "calibration_profile": cal["profile"],
            "bridge_terms": [],
            "spans": [],
            "latency_ms": float(latency_ms),
        }

        if decode_spans:
            # Extract per-candidate calibrated Head-3 span_logits across ALL `k_count` candidates
            # (so multi-permutation ensembles & open-corpus frontier expansion never miss any candidate).
            all_span_chunks: List[torch.Tensor] = []
            all_cand_token_scores: Dict[int, Dict[str, Any]] = {}

            if use_bidir and bsz == 2 and packed_rev is not None:
                span_fwd = head_out.span_logits[0].detach().float().cpu()
                span_rev = head_out.span_logits[1].detach().float().cpu()
                for c_idx in range(k_count):
                    s0, e0 = packed.cand_token_spans[c_idx]
                    s1, e1 = packed_rev.cand_token_spans[k_count - 1 - c_idx]
                    n_tok = min(max(0, e0 - s0), max(0, e1 - s1))
                    ch = (
                        0.5 * (span_fwd[s0 : s0 + n_tok] + span_rev[s1 : s1 + n_tok])
                        if n_tok > 0
                        else torch.zeros((0,), dtype=torch.float32)
                    )
                    all_span_chunks.append(ch)
                    cs = packed.cand_char_spans[c_idx][:n_tok]
                    all_cand_token_scores[int(c_idx)] = {
                        "cand_idx": int(c_idx),
                        "text": packed.cand_texts[c_idx],
                        "char_spans": cs,
                        "span_logits": [float(x) for x in ch.tolist()],
                    }
            else:
                span_row = head_out.span_logits[0].detach().float().cpu()
                for c_idx in range(k_count):
                    s_idx, e_idx = packed.cand_token_spans[c_idx]
                    ch = (
                        span_row[s_idx:e_idx]
                        if e_idx > s_idx
                        else torch.zeros((0,), dtype=torch.float32)
                    )
                    all_span_chunks.append(ch)
                    all_cand_token_scores[int(c_idx)] = {
                        "cand_idx": int(c_idx),
                        "text": packed.cand_texts[c_idx],
                        "char_spans": packed.cand_char_spans[c_idx],
                        "span_logits": [float(x) for x in ch.tolist()],
                    }

            top4_anchors = sorted(range(k_count), key=lambda i: (-scores[i], i))[: min(4, k_count)]
            top4_cand_token_weights = {int(c): all_cand_token_scores[int(c)] for c in top4_anchors}
            anchor_cands = top4_anchors if eff_anchor_mode == "top4" else list(selected_dynamic)

            kept_terms, spans = self._decode_head3_anchors(
                question=question,
                anchor_cands=anchor_cands,
                sel_texts=[all_cand_token_scores[int(c)]["text"] for c in anchor_cands],
                sel_cs_list=[all_cand_token_scores[int(c)]["char_spans"] for c in anchor_cands],
                sel_span_chunks=[all_span_chunks[int(c)] for c in anchor_cands],
                bm25=bm25,
                ada_cfg=ada_cfg,
                glr_cfg=glr_cfg,
            )
            out_dict["bridge_terms"] = kept_terms
            out_dict["spans"] = spans
            out_dict["top4_cand_token_weights"] = top4_cand_token_weights
            out_dict["per_cand_token_scores"] = all_cand_token_scores

        if self.set_head is not None and set_out is not None:
            self._attach_set_outputs(
                out_dict, set_out, row=0, return_set_logits=return_set_logits, cal_profile=cal
            )
        return out_dict

    def _decode_head3_anchors(
        self,
        *,
        question: str,
        anchor_cands: Sequence[int],
        sel_texts: Sequence[str],
        sel_cs_list: Sequence[List[Tuple[int, int]]],
        sel_span_chunks: Sequence[torch.Tensor],
        bm25: Optional[Any] = None,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Tuple[str, float]], List[Dict[str, Any]]]:
        """Extract AdaSparse K=8 bridge terms and GLR-Viterbi spans over the chosen anchor candidates."""
        sel_attn_list: List[np.ndarray] = []
        chunk_lens = [int(ch.numel()) for ch in sel_span_chunks]
        if sum(chunk_lens) > 0:
            cat_logits = torch.cat([ch for ch in sel_span_chunks if ch.numel() > 0], dim=0)
            cat_attn = F.softmax(cat_logits, dim=-1).numpy().astype(np.float32)
            offset = 0
            for ln in chunk_lens:
                if ln > 0:
                    sel_attn_list.append(cat_attn[offset : offset + ln])
                    offset += ln
                else:
                    sel_attn_list.append(np.zeros((0,), dtype=np.float32))
        else:
            sel_attn_list = [np.zeros((0,), dtype=np.float32) for _ in chunk_lens]

        ada_params = dict(ADA_CFG)
        if ada_cfg:
            ada_params.update(ada_cfg)
        kept_terms, _, _ = extract_adasparse_kept(
            question=question,
            p_texts=sel_texts,
            cs_list=sel_cs_list,
            attn_list=sel_attn_list,
            bm25=bm25,
            k_max=int(ada_params["k_max"]),
            alpha_mass=float(ada_params["alpha_mass"]),
            tau_rel=float(ada_params["tau_rel"]),
            w_right=int(ada_params["w_right"]),
            exclude_q=bool(ada_params["exclude_q"]),
        )

        glr_params = dict(GLR_BM25)
        if glr_cfg:
            glr_params.update(glr_cfg)
        raw_spans = decode_glr_spans_per_candidate(
            p_texts=sel_texts,
            cs_list=sel_cs_list,
            attn_list=sel_attn_list,
            cand_indices=list(range(len(anchor_cands))),
            tau0=float(glr_params["tau0"]),
            beta_open=float(glr_params["beta_open"]),
            beta_len=float(glr_params["beta_len"]),
            max_len=int(glr_params["max_len"]),
            w_right_pre=int(glr_params["w_right_pre"]),
        )
        spans: List[Dict[str, Any]] = []
        for sp in raw_spans:
            sp_mapped = dict(sp)
            sp_mapped["cand_idx"] = int(anchor_cands[int(sp["cand_idx"])])
            spans.append(sp_mapped)
        return kept_terms, spans

    def _attach_set_outputs(
        self,
        out_dict: Dict[str, Any],
        set_out: SetHeadOutputs,
        row: int,
        return_set_logits: bool = False,
        cal_profile: Optional[Dict[str, Any]] = None,
    ) -> None:
        assert self.set_head is not None
        cal = cal_profile or {}
        eff_util = str(cal.get("set_decode_utility") or "bayes_f1")
        t_ovr = cal.get("set_temperature")
        cb_ovr = cal.get("set_card_bias")
        dec = self.set_head.decode(
            set_out,
            row=row,
            utility=eff_util,
            temperature_override=t_ovr,
            card_bias_override=cb_ovr,
        )
        out_dict.update(dec)
        out_dict["raw_subset_logits_162"] = [
            float(x) for x in set_out.raw_subset_logits[row].detach().float().cpu().tolist()
        ]
        out_dict["subset_logits_162"] = [
            float(x) for x in set_out.subset_logits[row].detach().float().cpu().tolist()
        ]
        out_dict["top8_indices"] = list(dec["set_top_m_cands"])
        out_dict["count_logits"] = [
            float(x) for x in set_out.count_logits[row].detach().float().cpu().tolist()
        ]
        out_dict["set_temperature"] = (
            float(t_ovr) if t_ovr is not None else float(self.set_head.set_temperature.detach().cpu().item())
        )
        out_dict["set_card_bias"] = (
            [float(x) for x in cb_ovr]
            if cb_ovr is not None
            else [float(x) for x in self.set_head.set_card_bias.detach().float().cpu().tolist()]
        )
        if return_set_logits:
            out_dict["set_raw_subset_logits"] = set_out.raw_subset_logits[row].detach().cpu()
            out_dict["set_subset_logits"] = set_out.subset_logits[row].detach().cpu()
            out_dict["set_subset_valid"] = set_out.subset_valid[row].detach().cpu()
            out_dict["set_pi"] = set_out.pi[row].detach().cpu()
            out_dict["set_slot_valid"] = set_out.slot_valid[row].detach().cpu()

    @torch.inference_mode()
    def predict_pool_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[Any]],
        *,
        bm25: Optional[Any] = None,
        cand_bi_use_flex: Optional[bool] = None,
        batch_size: int = 16,
        decode_spans: bool = True,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        return_set_logits: bool = False,
        bridge_anchor_mode: Optional[str] = None,
        bidir_ensemble: Optional[bool] = None,
        calibration_profile: str = "default",
    ) -> List[Dict[str, Any]]:
        """Length-sorted batched inference across multiple pools (`B = batch_size`, scattered back in caller order).

        Numerically equivalent to `[predict_pool(q, cands, decode_spans=decode_spans) for q, cands in ...]`
        on unequal-length right-padded batches across both `cand_bi_fullattn` (SDPA/Flex) and `query_prefix_repeat`
        (float32 bit-exact, <=0.3 pp BF16 batch variance). When `bidir_ensemble` (or `self.bidir_ensemble`) is
        enabled, runs paired forward+reversed inference for each pool.
        """
        cal = self.resolve_calibration_profile(calibration_profile)
        eff_anchor_mode = (
            self.config.bridge_anchor_mode if bridge_anchor_mode is None else str(bridge_anchor_mode)
        )
        if eff_anchor_mode not in VALID_BRIDGE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid bridge_anchor_mode={eff_anchor_mode!r}; expected one of {VALID_BRIDGE_ANCHOR_MODES}"
            )
        n = len(questions)
        if n == 0:
            return []
        if len(candidates_list) != n:
            raise ValueError(f"questions ({n}) and candidates_list ({len(candidates_list)}) length mismatch")

        use_bidir = self.bidir_ensemble if bidir_ensemble is None else bool(bidir_ensemble)
        if use_bidir:
            return [
                self.predict_pool(
                    str(q),
                    cands,
                    bm25=bm25,
                    use_compiled=False,
                    ada_cfg=ada_cfg,
                    glr_cfg=glr_cfg,
                    bidir_ensemble=True,
                    return_set_logits=return_set_logits,
                    cand_bi_use_flex=cand_bi_use_flex,
                    decode_spans=decode_spans,
                    bridge_anchor_mode=eff_anchor_mode,
                    calibration_profile=calibration_profile,
                )
                for q, cands in zip(questions, candidates_list)
            ]

        self.eval()
        dev = self.device
        prev_flex = bool(self.config.cand_bi_use_flex)
        if cand_bi_use_flex is not None:
            self.config.cand_bi_use_flex = bool(cand_bi_use_flex)

        try:
            results: List[Optional[Dict[str, Any]]] = [None] * n
            non_empty_indices: List[int] = []
            packed_by_orig: Dict[int, Any] = {}
            for i, (q, cands) in enumerate(zip(questions, candidates_list)):
                if len(cands) == 0:
                    results[i] = self._empty_pool_prediction(
                        decode_spans=decode_spans, return_set_logits=return_set_logits
                    )
                else:
                    non_empty_indices.append(i)
                    packed_by_orig[i] = self.packer.pack_inference(str(q), cands)

            # Sort non-empty items by packed sequence length to minimize right-padding within each chunk.
            order = sorted(non_empty_indices, key=lambda i: (len(packed_by_orig[i].input_ids), i))
            bs = max(1, int(batch_size))
            tau_sel = (
                float(cal["tau_sel"])
                if cal["tau_sel"] is not None
                else float(self.heads.tau_sel.detach().cpu().item())
            )
            tau_stop = (
                float(cal["tau_stop"])
                if cal["tau_stop"] is not None
                else float(self.heads.tau_stop.detach().cpu().item())
            )

            for st in range(0, len(order), bs):
                chunk_idx = order[st : st + bs]
                chunk_packed = [packed_by_orig[i] for i in chunk_idx]
                batch = collate_packed_pools(chunk_packed, pad_token_id=self.pad_token_id)

                input_ids = batch["input_ids"].to(dev)
                attention_mask = batch["attention_mask"].to(dev)
                cand_token_mask = batch["cand_token_mask"].to(dev)
                tail_positions = batch["tail_positions"].to(dev)
                cand_valid_mask = batch["cand_valid_mask"].to(dev)
                token_to_cand = batch["token_to_cand"].to(dev)
                query_starts = batch["query_starts"].to(dev)

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                t0 = time.perf_counter()

                if self.set_head is not None:
                    r, h_suff, _, last_hidden, qk_layers = self._run_backbone_core(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        tail_positions=tail_positions,
                        cand_token_mask=cand_token_mask,
                        token_to_cand=token_to_cand,
                        query_starts=query_starts,
                        return_v2_extras=True,
                    )
                else:
                    r, h_suff, _ = self._run_backbone_core(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        tail_positions=tail_positions,
                        cand_token_mask=cand_token_mask,
                        token_to_cand=token_to_cand,
                        query_starts=query_starts,
                    )
                    last_hidden, qk_layers = None, []

                head_out = self.heads(
                    r=r,
                    h_suff=h_suff,
                    cand_token_mask=cand_token_mask,
                    cand_spans=batch["cand_spans"],
                    cand_valid_mask=cand_valid_mask,
                )

                set_out: Optional[SetHeadOutputs] = None
                if self.set_head is not None and last_hidden is not None:
                    set_out = self.set_head(
                        h_last=last_hidden,
                        h_suff=h_suff,
                        s_t=head_out.s_t,
                        cand_scores=head_out.cand_scores,
                        cand_valid_mask=cand_valid_mask,
                        token_to_cand=token_to_cand,
                        qk_layers=qk_layers,
                        num_key_value_groups=self.collector.num_key_value_groups,
                        scaling=self.collector.scaling,
                    )

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                per_item_ms = 1000.0 * (time.perf_counter() - t0) / float(len(chunk_idx))

                cand_scores_cpu = head_out.cand_scores.detach().float().cpu()
                member_probs_cpu = head_out.member_probs.detach().float().cpu()
                suff_probs_cpu = head_out.suff_probs.detach().float().cpu()
                suff_logits_cpu = head_out.suff_logits.detach().float().cpu()
                span_logits_cpu = head_out.span_logits.detach().float().cpu() if decode_spans else None

                for row_b, orig_i in enumerate(chunk_idx):
                    pk = chunk_packed[row_b]
                    k_i = len(pk.cand_texts)
                    scores = [float(x) for x in cand_scores_cpu[row_b, :k_i].tolist()]
                    probs = [float(x) for x in member_probs_cpu[row_b, :k_i].tolist()]
                    p_suff = float(suff_probs_cpu[row_b].item())
                    suff_logit = float(suff_logits_cpu[row_b].item())
                    if cal["suff_temperature"] is not None or cal["suff_bias"] is not None:
                        st = (
                            float(cal["suff_temperature"])
                            if cal["suff_temperature"] is not None
                            else float(self.heads.suff_temperature.detach().cpu().item())
                        )
                        sb = (
                            float(cal["suff_bias"])
                            if cal["suff_bias"] is not None
                            else float(self.heads.suff_bias.detach().cpu().item())
                        )
                        z_s = max(-60.0, min(60.0, (suff_logit + sb) / max(st, 1e-6)))
                        p_suff = float(1.0 / (1.0 + np.exp(-z_s)))
                    selected_dynamic = select_dynamic_k(
                        scores=scores,
                        probs=probs,
                        tau_sel=tau_sel,
                        min_k=int(cal["min_dynamic_k"]),
                        max_k=int(cal["max_dynamic_k"]),
                    )
                    out_dict: Dict[str, Any] = {
                        "scores": scores,
                        "probs": probs,
                        "selected_dynamic": selected_dynamic,
                        "p_sufficient": p_suff,
                        "suff_logit": suff_logit,
                        "stop_search": bool(p_suff >= tau_stop),
                        "calibration_profile": cal["profile"],
                        "bridge_terms": [],
                        "spans": [],
                        "latency_ms": float(per_item_ms),
                    }
                    if decode_spans and span_logits_cpu is not None:
                        span_row = span_logits_cpu[row_b]
                        all_span_chunks: List[torch.Tensor] = []
                        all_cand_token_scores: Dict[int, Dict[str, Any]] = {}
                        for c_idx in range(k_i):
                            s_idx, e_idx = pk.cand_token_spans[c_idx]
                            ch = (
                                span_row[s_idx:e_idx]
                                if e_idx > s_idx
                                else torch.zeros((0,), dtype=torch.float32)
                            )
                            all_span_chunks.append(ch)
                            all_cand_token_scores[int(c_idx)] = {
                                "cand_idx": int(c_idx),
                                "text": pk.cand_texts[c_idx],
                                "char_spans": pk.cand_char_spans[c_idx],
                                "span_logits": [float(x) for x in ch.tolist()],
                            }
                        top4_anchors = sorted(range(k_i), key=lambda j: (-scores[j], j))[: min(4, k_i)]
                        top4_w = {int(c): all_cand_token_scores[int(c)] for c in top4_anchors}
                        anchor_cands = top4_anchors if eff_anchor_mode == "top4" else list(selected_dynamic)
                        kept_terms, spans = self._decode_head3_anchors(
                            question=str(questions[orig_i]),
                            anchor_cands=anchor_cands,
                            sel_texts=[all_cand_token_scores[int(c)]["text"] for c in anchor_cands],
                            sel_cs_list=[all_cand_token_scores[int(c)]["char_spans"] for c in anchor_cands],
                            sel_span_chunks=[all_span_chunks[int(c)] for c in anchor_cands],
                            bm25=bm25,
                            ada_cfg=ada_cfg,
                            glr_cfg=glr_cfg,
                        )
                        out_dict["bridge_terms"] = kept_terms
                        out_dict["spans"] = spans
                        out_dict["top4_cand_token_weights"] = top4_w
                        out_dict["per_cand_token_scores"] = all_cand_token_scores

                    if self.set_head is not None and set_out is not None:
                        self._attach_set_outputs(
                            out_dict,
                            set_out,
                            row=row_b,
                            return_set_logits=return_set_logits,
                            cal_profile=cal,
                        )
                    results[orig_i] = out_dict

            return [r for r in results if r is not None]
        finally:
            self.config.cand_bi_use_flex = prev_flex

    def save_checkpoint(self, save_dir: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        """Save full E2E weights (backbone + heads + optional V2 set_head/rank_emb) and config cleanly."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.config)
        cfg_dict["sentinel_ids"] = list(self.config.sentinel_ids)
        if extra_meta:
            cfg_dict["extra_meta"] = extra_meta
        with open(out_dir / "scry_config.json", "w", encoding="utf-8") as f:
            json.dump(cfg_dict, f, indent=2)

        # Save HF backbone weights cleanly + heads state_dict.
        self.lm.save_pretrained(out_dir / "backbone")
        if hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(out_dir / "tokenizer")
        torch.save(self.heads.state_dict(), out_dir / "scry_heads.pt")
        if self.set_head is not None:
            torch.save(self.set_head.state_dict(), out_dir / "scry_set_head.pt")
        if self.rank_emb is not None:
            torch.save(self.rank_emb.state_dict(), out_dir / "scry_rank_emb.pt")
        return out_dir

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_dir: str | Path,
        dtype: torch.dtype = torch.bfloat16,
        device: Optional[torch.device | str] = None,
        local_files_only: bool = True,
    ) -> "ScryModel":
        """Load a trained BF16 or Mixed W4/W8 `ScryModel` checkpoint from disk."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cdir = Path(ckpt_dir)
        if (cdir / "quant_config.json").is_file() and (cdir / "quantized_backbone.safetensors").is_file():
            from scry.sdk.quantization import load_quantized_scry_checkpoint

            return load_quantized_scry_checkpoint(cdir, device=device, local_files_only=local_files_only)

        with open(cdir / "scry_config.json", "r", encoding="utf-8") as f:
            raw = json.load(f)
        raw.pop("extra_meta", None)
        raw["sentinel_ids"] = tuple(int(x) for x in raw.get("sentinel_ids", SENTINEL_ID_LIST))
        cfg = ScryConfig(**raw)

        tok_path = cdir / "tokenizer" if (cdir / "tokenizer").is_dir() else resolve_model_id(cfg.model_id)
        tokenizer = AutoTokenizer.from_pretrained(
            str(tok_path), trust_remote_code=True, local_files_only=local_files_only
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        attn_impl = cfg.attn_implementation
        if cfg.order_mode in ("block_diag_flex", "cand_bi_fullattn") and attn_impl == "flash_attention_2":
            attn_impl = "sdpa"

        lm = AutoModelForCausalLM.from_pretrained(
            str(cdir / "backbone"),
            dtype=dtype,
            attn_implementation=attn_impl,
            trust_remote_code=True,
            local_files_only=True,
        )
        model = cls(lm, tokenizer, cfg, init_sentinels=False)
        heads_state = torch.load(cdir / "scry_heads.pt", map_location="cpu", weights_only=True)
        # Backward compatibility: existing Stage-1 T-only checkpoints lack `suff_bias` -> 0.0 bit-identically.
        heads_state.setdefault("suff_bias", torch.tensor(0.0, dtype=torch.float32))
        model.heads.load_state_dict(heads_state)
        set_head_p = cdir / "scry_set_head.pt"
        if model.set_head is not None and set_head_p.is_file():
            sh_state = torch.load(set_head_p, map_location="cpu", weights_only=True)
            # Backward compatibility with older checkpoints lacking `set_card_bias`.
            sh_state.setdefault(
                "set_card_bias", torch.zeros(model.set_head.max_size, dtype=torch.float32)
            )
            model.set_head.load_state_dict(sh_state, strict=True)
        rank_emb_p = cdir / "scry_rank_emb.pt"
        if model.rank_emb is not None and rank_emb_p.is_file():
            model.rank_emb.load_state_dict(
                torch.load(rank_emb_p, map_location="cpu", weights_only=True), strict=True
            )
        model.calibration_profiles = cls._load_calibration_profiles_json(cdir)
        if device is not None:
            model = model.to(device)
        return model
