"""Faithful `MindscapeRAG/QRRanker` (`QRRanker-4B`, 25-layer truncated `Qwen3-4B`) Predictor.

Implements the exact official author prompt template, 25-layer truncation (`layers 0..24`), and
16-head Query-focused Retrieval (QR) attention scoring (`layers 17..24`) from
`MindscapeRAG/QRRanker` (`README.md` & `config.json`), loaded via native `Qwen3Model` + SDPA so
it runs cleanly offline under `transformers 5.x` with zero `flash-attn` dependency and loads
100% of all `276` checkpoint tensors.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

from scry.config import resolve_model_id
from scry.data.v2_locks import assert_pool_v2_locks
from scry.eval.v2_eval import TAU_F1_GRID, fit_tau_f1_on_tune_records

DEFAULT_QRRANKER_MODEL_ID = "MindscapeRAG/QRRanker"
DEFAULT_QR_HEAD_LIST: Tuple[Tuple[int, int], ...] = (
    (20, 15),
    (21, 11),
    (17, 27),
    (23, 10),
    (22, 4),
    (21, 10),
    (21, 8),
    (21, 18),
    (18, 15),
    (18, 19),
    (17, 25),
    (17, 17),
    (24, 13),
    (17, 4),
    (19, 12),
    (21, 31),
)


def _is_offline_env() -> bool:
    return (
        os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        or os.environ.get("TRANSFORMERS_OFFLINE", "0") == "1"
    )


def _resolve_qrranker_snapshot_dir(model_id: str = DEFAULT_QRRANKER_MODEL_ID) -> Path:
    """Resolve local cached snapshot directory for `MindscapeRAG/QRRanker` (works 100% offline)."""
    resolved = resolve_model_id(model_id)
    p = Path(resolved)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    snap = snapshot_download(resolved, local_files_only=_is_offline_env())
    return Path(snap)


def build_qrranker_prompt_and_spans(
    question: str,
    candidates: Sequence[str],
    tokenizer: Any,
    max_length: int = 32768,
) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]], List[int]]:
    """Format candidates using the exact official `QRRanker` prompt template and map token spans."""
    prompt_prefix = "<|im_start|>user\nHere are some retrieved chunks:\n\n"
    chunk_part = prompt_prefix
    chunk_char_ranges: List[Tuple[int, int]] = []

    for i, c_text in enumerate(candidates):
        chunk_part += f"[{i + 1}]"
        c_start = len(chunk_part)
        chunk_part += " " + str(c_text).strip()
        c_end = len(chunk_part)
        chunk_char_ranges.append((c_start, c_end))
        chunk_part += "\n\n"

    q_clean = str(question).strip()
    query_prefix = "Use the retrieved chunks to answer the user's query.\n\nQuery: "
    q_char_start = len(chunk_part) + len(query_prefix)
    q_char_end = q_char_start + len(q_clean)
    full_seq = chunk_part + query_prefix + q_clean

    enc = tokenizer(
        full_seq,
        max_length=int(max_length),
        truncation=True,
        return_tensors="pt",
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    offsets = enc["offset_mapping"][0].tolist()
    seq_len = int(input_ids.shape[1])

    char_to_tok: Dict[int, int] = {}
    for tok_i, (cs, ce) in enumerate(offsets):
        for ch_i in range(int(cs), int(ce)):
            char_to_tok[ch_i] = tok_i

    token_chunk_ranges: List[Tuple[int, int]] = []
    for cs, ce in chunk_char_ranges:
        if ce <= cs:
            token_chunk_ranges.append((0, 0))
            continue
        ts = char_to_tok.get(cs)
        if ts is None:
            # Find first mapped char within [cs, ce)
            ts = next((char_to_tok[c] for c in range(cs, ce) if c in char_to_tok), 0)
        te_last = char_to_tok.get(ce - 1)
        if te_last is None:
            te_last = next((char_to_tok[c] for c in range(ce - 1, cs - 1, -1) if c in char_to_tok), ts)
        token_chunk_ranges.append((int(ts), min(seq_len, int(te_last) + 1)))

    qs = char_to_tok.get(q_char_start)
    if qs is None:
        qs = next((char_to_tok[c] for c in range(q_char_start, q_char_end) if c in char_to_tok), max(0, seq_len - 1))
    qe_last = char_to_tok.get(max(q_char_start, q_char_end - 1))
    if qe_last is None:
        qe_last = seq_len - 1
    query_positions = list(range(int(qs), min(seq_len, int(qe_last) + 1)))
    if not query_positions:
        query_positions = [seq_len - 1]
    return input_ids, attention_mask, token_chunk_ranges, query_positions


class QRRanker4BPredictor:
    """Exact 25-layer `MindscapeRAG/QRRanker` (`Qwen3-4B` truncated) listwise reranker."""

    is_pairwise = False

    def __init__(
        self,
        model_id: str = DEFAULT_QRRANKER_MODEL_ID,
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        max_length: int = 32768,
        name: str = "qrranker_4b",
    ):
        from transformers import AutoTokenizer
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
        from transformers.models.qwen3.modeling_qwen3 import Qwen3Model

        self.name = name
        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_length = int(max_length)

        snap_dir = _resolve_qrranker_snapshot_dir(model_id)
        raw_cfg = json.loads((snap_dir / "config.json").read_text(encoding="utf-8"))
        self.qr_end_layer = int(raw_cfg.get("qr_end_layer", 25))
        qr_heads_raw = raw_cfg.get("qr_head_list") or list(DEFAULT_QR_HEAD_LIST)
        self.qr_head_list: List[Tuple[int, int]] = [(int(layer_idx), int(head_idx)) for layer_idx, head_idx in qr_heads_raw]
        self.heads_by_layer: Dict[int, List[int]] = defaultdict(list)
        for l_idx, h_idx in self.qr_head_list:
            self.heads_by_layer[l_idx].append(h_idx)

        # Build exact 25-layer Qwen3Config matching checkpoint's 276 tensors (`layers.0..24` + `embed_tokens`)
        cfg_dict = dict(raw_cfg)
        cfg_dict.pop("auto_map", None)
        cfg_dict["num_hidden_layers"] = self.qr_end_layer
        cfg_dict["layer_types"] = ["full_attention"] * self.qr_end_layer
        cfg_dict["use_cache"] = False
        cfg = Qwen3Config(**cfg_dict)

        self.tokenizer = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True)
        self.model = Qwen3Model.from_pretrained(
            str(snap_dir),
            config=cfg,
            dtype=dtype,
            attn_implementation=attn_implementation,
            local_files_only=True,
        ).to(self.device)
        self.model.eval()
        self._num_kv_groups = int(cfg.num_attention_heads // cfg.num_key_value_heads)
        self._head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        self._scale = 1.0 / math.sqrt(float(self._head_dim))

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Score candidates with exact 16-head QR attention scoring (`layers 17..24`)."""
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv

        if not candidates:
            return {"scores": [], "probs": [], "latency_ms": 0.0}

        input_ids, attention_mask, token_chunk_ranges, query_positions = build_qrranker_prompt_and_spans(
            question=question,
            candidates=candidates,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
        )
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        q_pos_t = torch.tensor(query_positions, dtype=torch.long, device=self.device)
        query_upper_bound = int(query_positions[-1]) + 1
        q_len = len(query_positions)

        # Precompute causal mask for [1, q_len, query_upper_bound] matching `get_attn_weights`.
        # Token at query_positions[qi] can attend to keys 0 .. query_positions[qi] inclusive.
        k_pos_t = torch.arange(query_upper_bound, device=self.device).unsqueeze(0)  # [1, L_u]
        causal_allowed = k_pos_t <= q_pos_t.unsqueeze(1)  # [q_len, L_u] bool

        layer_chunk_scores: List[torch.Tensor] = []
        hooks = []

        def _make_pre_hook(layer_idx: int, target_heads: List[int], attn_mod: Any):
            h_idx_t = torch.tensor(target_heads, dtype=torch.long, device=self.device)

            def _pre(_mod, args, hook_kwargs):
                hs = args[0] if len(args) > 0 else hook_kwargs["hidden_states"]
                pos_emb = args[1] if len(args) > 1 else hook_kwargs["position_embeddings"]
                input_shape = hs.shape[:-1]
                hidden_shape = (*input_shape, -1, attn_mod.head_dim)

                q_all = attn_mod.q_norm(attn_mod.q_proj(hs).view(hidden_shape)).transpose(1, 2)
                k_all = attn_mod.k_norm(attn_mod.k_proj(hs).view(hidden_shape)).transpose(1, 2)
                cos, sin = pos_emb
                q_all, k_all = apply_rotary_pos_emb(q_all, k_all, cos, sin)
                k_exp = repeat_kv(k_all, attn_mod.num_key_value_groups)

                # Slice ONLY the exact QR heads in this layer & query positions
                q_sel = q_all[:, h_idx_t, :, :][:, :, q_pos_t, :].float()  # [1, n_h, q_len, Dh]
                k_sel = k_exp[:, h_idx_t, :query_upper_bound, :].float()  # [1, n_h, L_u, Dh]

                attn_logits = torch.matmul(q_sel * self._scale, k_sel.transpose(-1, -2))  # [1, n_h, q_len, L_u]
                attn_logits = attn_logits.masked_fill(~causal_allowed.view(1, 1, q_len, query_upper_bound), -1e9)
                attn_w = torch.softmax(attn_logits, dim=-1).mean(dim=-2)  # [1, n_h, L_u]

                c_sc = torch.stack(
                    [
                        attn_w[:, :, s:e].sum(dim=-1) if e > s else torch.zeros_like(attn_w[:, :, 0])
                        for s, e in token_chunk_ranges
                    ],
                    dim=-1,
                )  # [1, n_h, K]
                layer_chunk_scores.append(c_sc.sum(dim=1).squeeze(0))  # [K]

            return _pre

        for l_idx, h_list in self.heads_by_layer.items():
            attn_mod = self.model.layers[l_idx].self_attn
            hooks.append(attn_mod.register_forward_pre_hook(_make_pre_hook(l_idx, h_list, attn_mod), with_kwargs=True))

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        try:
            _ = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        lat_ms = 1000.0 * (time.perf_counter() - t0)

        scores_t = torch.stack(layer_chunk_scores, dim=0).sum(dim=0)  # [K]
        scores = [float(x) for x in scores_t.detach().cpu().tolist()]
        lo, hi = min(scores), max(scores)
        norm_probs = [(s - lo) / max(hi - lo, 1e-8) for s in scores]
        return {
            "scores": scores,
            "probs": norm_probs,
            "latency_ms": round(float(lat_ms), 3),
        }


def fit_external_tau_f1_on_tune(
    tune_records: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Fit both `[2, 4]`-clamped AND `[1, 4]`-clamped normalized-score `tau_f1^ext` strictly on `musique_dev_tune`."""
    assert_pool_v2_locks(tune_records, context="fit_external_tau_f1_on_tune")
    tau_2_4 = fit_tau_f1_on_tune_records(tune_records, clamped_2_4=True)

    # Also fit [1, 4]-clamped for variable-cardinality Exact-Set EM analysis
    f1_sum = np.zeros(len(TAU_F1_GRID), dtype=np.float64)
    for it in tune_records:
        scores = [float(x) for x in it["scores"]]
        probs_raw = it.get("probs")
        if probs_raw is not None and len(probs_raw) == len(scores):
            probs = [float(x) for x in probs_raw]
        else:
            lo, hi = min(scores), max(scores)
            probs = [(s - lo) / max(hi - lo, 1e-8) for s in scores]
        gold = set(int(x) for x in it["gold_indices"])
        order = sorted(range(len(scores)), key=lambda j: (-scores[j], j))
        k_f1 = [0.0] * (len(order) + 1)
        tp = 0
        for k in range(1, len(order) + 1):
            if order[k - 1] in gold:
                tp += 1
            k_f1[k] = (2.0 * tp / (k + len(gold))) if tp > 0 else 0.0
        p_arr = np.asarray([probs[j] for j in order], dtype=np.float64)
        counts = (p_arr[:, None] >= TAU_F1_GRID[None, :]).sum(axis=0)
        ks = np.clip(counts, 1, min(4, len(order)))
        for gi in range(len(TAU_F1_GRID)):
            f1_sum[gi] += k_f1[int(ks[gi])]
    tau_1_4 = float(TAU_F1_GRID[int(np.argmax(f1_sum))])
    return {"tau_f1_ext_clamped_2_4": round(tau_2_4, 6), "tau_f1_ext_clamped_1_4": round(tau_1_4, 6)}
