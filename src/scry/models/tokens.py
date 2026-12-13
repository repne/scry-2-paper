"""Zero-resize sentinel token binding and order-permuted input packing for Scry."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

# 4 unused high vocab IDs strictly inside 248058..248319 (and strictly above
# Qwen3.5's highest existing added token 248076 '<|audio_pad|>') on both 0.8B and 4B.
SENTINEL_NAMES: Tuple[str, ...] = (
    "<read_rank>",
    "<read_hop>",
    "<read_suff>",
    "<read_span>",
)
SENTINEL_IDS: Dict[str, int] = {
    "<read_rank>": 248300,
    "<read_hop>": 248301,
    "<read_suff>": 248302,
    "<read_span>": 248303,
}
SENTINEL_ID_LIST: Tuple[int, ...] = tuple(SENTINEL_IDS[name] for name in SENTINEL_NAMES)

# Index of each sentinel within the 4-token tail window.
TAIL_IDX_RANK = 0
TAIL_IDX_HOP = 1
TAIL_IDX_SUFF = 2
TAIL_IDX_SPAN = 3

# Semantic seed phrases used to initialize the 4 sentinel embeddings without resizing.
SENTINEL_SEMANTIC_SEEDS: Dict[str, Tuple[str, ...]] = {
    "<read_rank>": ("rank", "relevant", "evidence", "document"),
    "<read_hop>": ("bridge", "hop", "chain", "connect"),
    "<read_suff>": ("sufficient", "complete", "enough", "answerable"),
    "<read_span>": ("span", "answer", "entity", "extract"),
}

VALID_ORDER_MODES = ("standard", "query_prefix_repeat", "block_diag_flex", "cand_bi_fullattn")
# Order modes that prepend `[Question] <sep>` before the candidates (query-prefix repeat layout).
QUERY_PREFIX_ORDER_MODES = ("query_prefix_repeat", "cand_bi_fullattn")


def validate_sentinel_ids(
    vocab_size: int,
    tokenizer: Any = None,
    sentinel_ids: Sequence[int] = SENTINEL_ID_LIST,
) -> Tuple[int, ...]:
    """Validate sentinel IDs are strictly within vocab bounds and unused by tokenizer."""
    ids = tuple(int(i) for i in sentinel_ids)
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError(f"Expected 4 distinct sentinel IDs, got {ids}")
    for tid in ids:
        if not (0 <= tid < vocab_size):
            raise ValueError(f"Sentinel token ID {tid} out of vocab bounds [0, {vocab_size})")
    if vocab_size >= 248320:
        for tid in ids:
            if not (248058 <= tid <= 248319):
                raise ValueError(
                    f"Qwen3.5 sentinel ID {tid} must reside in unused high range 248058..248319"
                )
    if tokenizer is not None:
        added = getattr(tokenizer, "added_tokens_decoder", None) or {}
        collisions = [tid for tid in ids if tid in added]
        if collisions:
            raise ValueError(
                f"Sentinel IDs {collisions} collide with existing added tokens: "
                f"{[str(added[c]) for c in collisions]}"
            )
    return ids


def resolve_sentinel_ids_for_vocab(vocab_size: int, tokenizer: Any = None) -> Tuple[int, ...]:
    """Return canonical Qwen3.5 sentinel IDs (`248300..248303`), or top-4 IDs for tiny test configs."""
    if vocab_size >= 248320:
        return validate_sentinel_ids(vocab_size, tokenizer=tokenizer, sentinel_ids=SENTINEL_ID_LIST)
    # Small synthetic configs used in fast CPU unit tests.
    if vocab_size < 16:
        raise ValueError(f"Vocab size {vocab_size} too small for 4 sentinel tokens")
    ids = tuple(vocab_size - 4 + i for i in range(4))
    return validate_sentinel_ids(vocab_size, tokenizer=tokenizer, sentinel_ids=ids)


@torch.no_grad()
def initialize_sentinel_embeddings(
    model: nn.Module,
    tokenizer: Any,
    sentinel_ids: Optional[Sequence[int]] = None,
) -> Tuple[int, ...]:
    """Initialize 4 sentinel rows of the tied embedding table from semantic seed words.

    Preserves exact embedding matrix shape (`0` resize, e.g. `248,320` on Qwen3.5).
    """
    embed_layer = model.get_input_embeddings()
    if embed_layer is None:
        raise ValueError("Model does not expose input embeddings via get_input_embeddings()")
    weight = embed_layer.weight
    vocab_size = int(weight.shape[0])
    ids = (
        validate_sentinel_ids(vocab_size, tokenizer=tokenizer, sentinel_ids=sentinel_ids)
        if sentinel_ids is not None
        else resolve_sentinel_ids_for_vocab(vocab_size, tokenizer=tokenizer)
    )

    for name, tid in zip(SENTINEL_NAMES, ids):
        seed_words = SENTINEL_SEMANTIC_SEEDS[name]
        seed_token_ids: List[int] = []
        if tokenizer is not None:
            for w in seed_words:
                encoded = tokenizer.encode(f" {w}", add_special_tokens=False)
                if not encoded:
                    encoded = tokenizer.encode(w, add_special_tokens=False)
                for etid in encoded:
                    if 0 <= int(etid) < vocab_size and int(etid) not in ids:
                        seed_token_ids.append(int(etid))
        if seed_token_ids:
            idx_t = torch.tensor(seed_token_ids, dtype=torch.long, device=weight.device)
            mean_vec = weight.index_select(0, idx_t).float().mean(dim=0).to(dtype=weight.dtype)
            weight.data[tid].copy_(mean_vec)
        else:
            # Fallback for mock tokenizers in CPU tests: deterministic mean over first 8 tokens.
            idx_t = torch.arange(min(8, vocab_size - 4), dtype=torch.long, device=weight.device)
            mean_vec = weight.index_select(0, idx_t).float().mean(dim=0).to(dtype=weight.dtype)
            weight.data[tid].copy_(mean_vec)

    # Verify table was NEVER resized.
    assert int(embed_layer.weight.shape[0]) == vocab_size, "Embedding table size changed!"
    return ids


@dataclass
class PackedPool:
    """Single packed multi-candidate sequence with exact candidate & bridge token spans."""

    input_ids: List[int]
    cand_token_spans: List[Tuple[int, int]]  # Per-permuted-candidate [start, end) in input_ids
    cand_char_spans: List[List[Tuple[int, int]]]  # Per-permuted-candidate token->char spans
    cand_texts: List[str]  # Formatted candidate texts in permuted order
    tail_positions: Tuple[int, int, int, int]  # Absolute positions of the 4 <read_*> tokens
    query_start: int  # Start of the trailing <q_sep> + Query (+ tail) global region
    perm: List[int]  # perm[new_k] = orig_k
    inv_perm: List[int]  # inv_perm[orig_k] = new_k
    gold_mask: Optional[List[int]] = None  # len K, 1/0 in permuted order
    gold_hop_order: Optional[List[int]] = None  # Permuted candidate indices ordered by hop_idx
    bridge_token_labels: Optional[List[int]] = None  # len L, 1 on bridge-answer tokens in I_C
    has_bridge_span: bool = False
    sufficient: Optional[int] = None
    order_mode: str = "standard"


def _tokenize_with_offsets(
    tokenizer: Any,
    text: str,
    max_tokens: Optional[int] = None,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Tokenize `text` without special tokens, returning `(input_ids, char_spans)`."""
    try:
        enc = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=max_tokens is not None,
            max_length=max_tokens,
        )
        ids = [int(x) for x in enc["input_ids"]]
        offsets = [(int(s), int(e)) for s, e in enc["offset_mapping"]]
        if max_tokens is not None and len(ids) > max_tokens:
            ids = ids[:max_tokens]
            offsets = offsets[:max_tokens]
        return ids, offsets
    except (NotImplementedError, KeyError, TypeError):
        # Fallback for slow or synthetic tokenizers without offset_mapping.
        ids = [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
        if max_tokens is not None:
            ids = ids[:max_tokens]
        n = len(ids)
        if n == 0:
            return [], []
        step = max(1, len(text) // max(1, n))
        offsets = []
        pos = 0
        for i in range(n):
            end = len(text) if i == n - 1 else min(len(text), pos + step)
            offsets.append((pos, end))
            pos = end
        return ids, offsets


def _find_term_char_spans(text: str, terms: Sequence[str]) -> List[Tuple[int, int]]:
    """Fallback character span finder for bridge target_terms when char_start/end == -1."""
    spans: List[Tuple[int, int]] = []
    low = text.lower()
    for term in terms:
        t = term.strip().lower()
        if not t:
            continue
        for m in re.finditer(r"\b" + re.escape(t) + r"\b", low):
            spans.append((m.start(), m.end()))
    return spans


def extract_candidate_text(cand: Any) -> str:
    """Extract canonical formatted candidate text from dict or string."""
    if isinstance(cand, str):
        return cand
    if isinstance(cand, dict):
        if "formatted" in cand and cand["formatted"] is not None:
            return str(cand["formatted"])
        title = str(cand.get("title", "") or "").strip()
        text = str(cand.get("text", "") or "").strip()
        return f"{title}: {text}" if title else text
    return str(cand)


class ScryInputPacker:
    """Packs `[C_pi(1)] <sep> ... <sep> [C_pi(K)] <q_sep> [Query] <read_*>` cleanly."""

    def __init__(
        self,
        tokenizer: Any,
        sentinel_ids: Sequence[int] = SENTINEL_ID_LIST,
        order_mode: str = "standard",
        max_cand_tokens: int = 256,
        max_query_tokens: int = 128,
        sep_text: str = "\n\n---\n\n",
        q_sep_text: str = "\n\nQuestion: ",
        q_prefix_text: str = "Question: ",
    ) -> None:
        if order_mode not in VALID_ORDER_MODES:
            raise ValueError(f"Unsupported order_mode={order_mode!r}; expected one of {VALID_ORDER_MODES}")
        self.tokenizer = tokenizer
        self.sentinel_ids = tuple(int(x) for x in sentinel_ids)
        if len(self.sentinel_ids) != 4:
            raise ValueError(f"Expected 4 sentinel IDs, got {self.sentinel_ids}")
        self.order_mode = order_mode
        self.max_cand_tokens = int(max_cand_tokens)
        self.max_query_tokens = int(max_query_tokens)
        self.sep_ids = [int(x) for x in tokenizer.encode(sep_text, add_special_tokens=False)]
        self.q_sep_ids = [int(x) for x in tokenizer.encode(q_sep_text, add_special_tokens=False)]
        self.q_prefix_ids = [int(x) for x in tokenizer.encode(q_prefix_text, add_special_tokens=False)]
        if not self.sep_ids:
            self.sep_ids = [int(getattr(tokenizer, "eos_token_id", 0) or 0)]
        if not self.q_sep_ids:
            self.q_sep_ids = list(self.sep_ids)

    def pack_inference(
        self,
        question: str,
        candidates: Sequence[Any],
        perm: Optional[Sequence[int]] = None,
    ) -> PackedPool:
        """Pack an inference pool (preserving candidate order unless `perm` is given)."""
        k_count = len(candidates)
        if perm is None:
            perm_list = list(range(k_count))
        else:
            perm_list = [int(i) for i in perm]
            if sorted(perm_list) != list(range(k_count)):
                raise ValueError(f"Invalid permutation {perm_list} for K={k_count}")
        inv_perm = [0] * k_count
        for new_idx, orig_idx in enumerate(perm_list):
            inv_perm[orig_idx] = new_idx

        q_ids, _ = _tokenize_with_offsets(self.tokenizer, question, max_tokens=self.max_query_tokens)

        input_ids: List[int] = []
        if self.order_mode in QUERY_PREFIX_ORDER_MODES:
            input_ids.extend(self.q_prefix_ids)
            input_ids.extend(q_ids)
            input_ids.extend(self.sep_ids)

        cand_token_spans: List[Tuple[int, int]] = []
        cand_char_spans: List[List[Tuple[int, int]]] = []
        cand_texts: List[str] = []

        for new_k, orig_k in enumerate(perm_list):
            if new_k > 0:
                input_ids.extend(self.sep_ids)
            c_text = extract_candidate_text(candidates[orig_k])
            c_ids, c_offsets = _tokenize_with_offsets(
                self.tokenizer, c_text, max_tokens=self.max_cand_tokens
            )
            start = len(input_ids)
            input_ids.extend(c_ids)
            end = len(input_ids)
            cand_token_spans.append((start, end))
            cand_char_spans.append(c_offsets)
            cand_texts.append(c_text)

        query_start = len(input_ids)
        input_ids.extend(self.q_sep_ids)
        input_ids.extend(q_ids)

        tail_start = len(input_ids)
        input_ids.extend(self.sentinel_ids)
        tail_positions = (
            tail_start + TAIL_IDX_RANK,
            tail_start + TAIL_IDX_HOP,
            tail_start + TAIL_IDX_SUFF,
            tail_start + TAIL_IDX_SPAN,
        )

        return PackedPool(
            input_ids=input_ids,
            cand_token_spans=cand_token_spans,
            cand_char_spans=cand_char_spans,
            cand_texts=cand_texts,
            tail_positions=tail_positions,
            query_start=query_start,
            perm=perm_list,
            inv_perm=inv_perm,
            order_mode=self.order_mode,
        )

    def pack_training_item(
        self,
        item: Dict[str, Any],
        rng: Optional[random.Random] = None,
        permute: bool = True,
        frontier_only_head3: bool = False,
    ) -> PackedPool:
        """Pack a training/validation pool item with optional random candidate permutation `pi`.

        Accurately maps `gold_indices`, `gold_hop_order`, and `bridge_spans` into the
        permuted sequence coordinates. When `frontier_only_head3=True` (Scry V2), Head-3 span
        labels on insufficient pools are restricted to the frontier bridge `H_r -> H_{r+1}`
        (see `select_frontier_bridge_spans`) without mutating the schedule item.
        """
        candidates = item["candidates"]
        k_count = len(candidates)
        perm = list(range(k_count))
        if permute and k_count > 1:
            if rng is not None:
                rng.shuffle(perm)
            else:
                random.shuffle(perm)

        packed = self.pack_inference(item["question"], candidates, perm=perm)
        inv_perm = packed.inv_perm

        gold_set_orig = set(int(i) for i in item.get("gold_indices", []))
        gold_mask = [1 if orig_k in gold_set_orig else 0 for orig_k in perm]
        packed.gold_mask = gold_mask

        # Map hop order [H_1, H_2, ...] into permuted candidate indices.
        raw_hop_order = item.get("gold_hop_order")
        if raw_hop_order is not None:
            packed.gold_hop_order = [
                inv_perm[int(orig_k)] for orig_k in raw_hop_order if 0 <= int(orig_k) < k_count
            ]
        else:
            # Derive from candidate hop_idx if present.
            hop_pairs: List[Tuple[int, int]] = []
            for new_k, orig_k in enumerate(perm):
                cand = candidates[orig_k]
                if isinstance(cand, dict) and cand.get("is_gold") and cand.get("hop_idx") is not None:
                    hop_pairs.append((int(cand["hop_idx"]), new_k))
            hop_pairs.sort(key=lambda x: x[0])
            packed.gold_hop_order = [nk for _, nk in hop_pairs]

        # Build token-level Head-3 bridge-answer span mask strictly inside candidate tokens I_C.
        seq_len = len(packed.input_ids)
        bridge_labels = [0] * seq_len
        has_bridge = False

        span_source = (
            select_frontier_bridge_spans(item)
            if frontier_only_head3
            else (item.get("bridge_spans", []) or [])
        )
        for bspan in span_source:
            orig_c = int(bspan.get("cand_idx", -1))
            if not (0 <= orig_c < k_count):
                continue
            new_c = inv_perm[orig_c]
            tok_start, tok_end = packed.cand_token_spans[new_c]
            if tok_end <= tok_start:
                continue
            char_spans = packed.cand_char_spans[new_c]
            c_text = packed.cand_texts[new_c]

            cs = int(bspan.get("char_start", -1))
            ce = int(bspan.get("char_end", -1))
            target_char_ranges: List[Tuple[int, int]] = []
            if 0 <= cs < ce <= len(c_text):
                target_char_ranges.append((cs, ce))
            else:
                ans = str(bspan.get("answer", "") or "").strip()
                if ans:
                    pos = c_text.lower().find(ans.lower())
                    if pos >= 0:
                        target_char_ranges.append((pos, pos + len(ans)))
                if not target_char_ranges:
                    terms = bspan.get("target_terms") or []
                    target_char_ranges.extend(_find_term_char_spans(c_text, terms))

            for rs, re_ in target_char_ranges:
                for local_ti, (ts, te) in enumerate(char_spans):
                    if te > rs and ts < re_:
                        bridge_labels[tok_start + local_ti] = 1
                        has_bridge = True

        packed.bridge_token_labels = bridge_labels
        packed.has_bridge_span = has_bridge
        if "sufficient" in item and item["sufficient"] is not None:
            packed.sufficient = int(item["sufficient"])
        return packed


def select_frontier_bridge_spans(item: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Frontier-only Head-3 bridge spans for causal prefix-hop training.

    - Sufficient / complete-chain pools (`sufficient == 1`, or all `n_hops` hops present):
      returns `bridge_spans` unchanged.
    - Insufficient pools: let `r` be the largest hop index such that hops `0..r` are ALL present
      (contiguous causal prefix). Returns only the span with `hop_idx == r` (the `H_r -> H_{r+1}`
      bridge pointing at the first missing hop). Returns `[]` when `H_1` itself is missing (`r < 0`).
    Never mutates `item`.
    """
    spans = list(item.get("bridge_spans") or [])
    n_hops = int(item.get("n_hops", 0) or 0)
    present = {
        int(c["hop_idx"])
        for c in item.get("candidates", [])
        if isinstance(c, dict) and c.get("is_gold") and c.get("hop_idx") is not None
    }
    r = -1
    while (r + 1) in present:
        r += 1
    suff = item.get("sufficient")
    if (suff is not None and int(suff) == 1) or (n_hops > 0 and r >= n_hops - 1):
        return spans
    if r < 0:
        return []
    return [sp for sp in spans if int(sp.get("hop_idx", -999)) == r]


def collate_packed_pools(
    pools: Sequence[PackedPool],
    pad_token_id: int,
) -> Dict[str, Any]:
    """Right-pad a batch of `PackedPool` objects into tensors ready for `ScryModel`."""
    bsz = len(pools)
    max_len = max(len(p.input_ids) for p in pools)
    max_k = max(len(p.cand_token_spans) for p in pools)

    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    cand_token_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    token_to_cand = torch.full((bsz, max_len), -1, dtype=torch.long)
    tail_positions = torch.zeros((bsz, 4), dtype=torch.long)
    query_starts = torch.zeros((bsz,), dtype=torch.long)

    cand_valid_mask = torch.zeros((bsz, max_k), dtype=torch.bool)
    has_gold = any(p.gold_mask is not None for p in pools)
    gold_mask: Optional[torch.Tensor] = torch.zeros((bsz, max_k), dtype=torch.float32) if has_gold else None
    sufficient = torch.full((bsz,), -1.0, dtype=torch.float32)
    bridge_token_labels = torch.zeros((bsz, max_len), dtype=torch.float32)
    has_bridge_span = torch.zeros((bsz,), dtype=torch.bool)

    cand_spans_batch: List[List[Tuple[int, int]]] = []
    gold_hop_orders: List[List[int]] = []

    for b, p in enumerate(pools):
        seq_len = len(p.input_ids)
        input_ids[b, :seq_len] = torch.tensor(p.input_ids, dtype=torch.long)
        attention_mask[b, :seq_len] = 1
        tail_positions[b] = torch.tensor(p.tail_positions, dtype=torch.long)
        query_starts[b] = int(p.query_start)

        for k_idx, (s, e) in enumerate(p.cand_token_spans):
            cand_valid_mask[b, k_idx] = True
            if e > s:
                cand_token_mask[b, s:e] = True
                token_to_cand[b, s:e] = k_idx
        cand_spans_batch.append(list(p.cand_token_spans))

        if p.gold_mask is not None and gold_mask is not None:
            for k_idx, val in enumerate(p.gold_mask):
                gold_mask[b, k_idx] = float(val)
        gold_hop_orders.append(list(p.gold_hop_order or []))

        if p.sufficient is not None:
            sufficient[b] = float(p.sufficient)
        if p.bridge_token_labels is not None:
            bridge_token_labels[b, :seq_len] = torch.tensor(p.bridge_token_labels, dtype=torch.float32)
        has_bridge_span[b] = bool(p.has_bridge_span)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "cand_token_mask": cand_token_mask,
        "token_to_cand": token_to_cand,
        "tail_positions": tail_positions,
        "query_starts": query_starts,
        "cand_spans": cand_spans_batch,
        "cand_valid_mask": cand_valid_mask,
        "gold_mask": gold_mask,
        "gold_hop_orders": gold_hop_orders,
        "sufficient": sufficient,
        "bridge_token_labels": bridge_token_labels,
        "has_bridge_span": has_bridge_span,
        "order_mode": pools[0].order_mode if pools else "standard",
    }
