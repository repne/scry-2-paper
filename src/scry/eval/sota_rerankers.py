"""External reranker predictor wrappers for Scry 2 evaluation.

Implements offline-capable `ControllerPredictor` wrappers for:
  1. `jina_v3_5`: `jinaai/jina-reranker-v3.5` (0.6B listwise reranker)
  2. `jina_v3`: `jinaai/jina-reranker-v3` (0.6B listwise reranker)
  3. `bge_v2_m3`: `BAAI/bge-reranker-v2-m3` (568M cross-encoder; native sigmoid `probs`)
  4. `qrranker_4b`: `MindscapeRAG/QRRanker` (4B 25-layer 16-head QR attention)
  5. `qwen3_reranker_4b`: `Qwen/Qwen3-Reranker-4B` (4B `"yes"/"no"` token-logit template)
  6. `blockrank_7b`: `quicktensor/blockrank-msmarco-mistral-7b` (7B zero-decode block-sparse attention at `aux_layer_idx=20`)
  7. `reasonrank_7b`: `liuwenhan/reasonrank-7B` (7B RL reasoning listwise reranker with sliding-window support for `d > 20`)
"""

from __future__ import annotations

import inspect
import math
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scry.config import resolve_model_id
from scry.eval.answerer import is_offline_mode
from scry.eval.baselines import BGERerankerV2M3Predictor, _sync_cuda
from scry.eval.qrranker import QRRanker4BPredictor


def _minmax_probs(scores: Sequence[float]) -> List[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    denom = max(hi - lo, 1e-8)
    return [float((s - lo) / denom) for s in scores]


# ---------------------------------------------------------------------------
# 1. jinaai/jina-reranker-v3.5 (0.6B listwise reranker)
# ---------------------------------------------------------------------------


class JinaRerankerV35Predictor:
    """Wrapper for `jinaai/jina-reranker-v3.5` (and `v3`) matching its `rerank()` signature."""

    name = "jina_reranker_v3_5"
    is_pairwise = False

    def __init__(
        self,
        model_id: str = "jinaai/jina-reranker-v3.5",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_doc_length: int = 512,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        self.name = "jina_reranker_v3_5" if "3.5" in str(model_id) else "jina_reranker_v3"
        self.model_id = resolve_model_id(str(model_id))
        self.device = torch.device(device)
        self.max_doc_length = int(max_doc_length)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)

        self.tok = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True, local_files_only=offline)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.unk_token or self.tok.eos_token
        self.tok.padding_side = "left"

        self.model = (
            AutoModel.from_pretrained(
                self.model_id,
                dtype=dtype,
                trust_remote_code=True,
                local_files_only=offline,
            )
            .to(self.device)
            .eval()
        )
        # Attach local offline tokenizer so `rerank()` does not hit the network.
        self.model._tokenizer = self.tok
        self.model.lm_head = nn.Identity()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._rerank_accepts_max_doc = "max_doc_length" in inspect.signature(self.model.rerank).parameters

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if not candidates:
            return {"scores": [], "probs": [], "p_sufficient": None, "bridge_terms": [], "spans": [], "latency_ms": 0.0}
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        if self._rerank_accepts_max_doc:
            res = self.model.rerank(
                question,
                list(candidates),
                top_n=len(candidates),
                max_doc_length=self.max_doc_length,
            )
        else:
            res = self.model.rerank(
                question,
                list(candidates),
                top_n=len(candidates),
            )
        scores = [0.0] * len(candidates)
        for r in res:
            scores[int(r["index"])] = float(r["relevance_score"])
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": scores,
            "probs": _minmax_probs(scores),
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": round(float(ms), 3),
        }


# ---------------------------------------------------------------------------
# 2. BAAI/bge-reranker-v2-m3 (568M, native calibrated sigmoid probs)
# ---------------------------------------------------------------------------


class BGERerankerV2M3ClosurePredictor:
    """Wraps `BGERerankerV2M3Predictor`, exposing its native calibrated sigmoid probabilities in `probs`."""

    name = "bge_reranker_v2_m3"
    is_pairwise = True

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 512,
        batch_size: int = 32,
        local_files_only: Optional[bool] = None,
    ):
        self._inner = BGERerankerV2M3Predictor(
            model_id=model_id,
            device=device,
            dtype=dtype,
            max_length=max_length,
            batch_size=batch_size,
            local_files_only=local_files_only,
        )

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        out = self._inner.predict_pool(question, candidates, bm25=bm25)
        raw_p = out.get("raw_probs")
        out["probs"] = [float(p) for p in raw_p] if raw_p is not None else _minmax_probs(out["scores"])
        return out

    @torch.inference_mode()
    def predict_pool_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[str]],
        pair_batch_size: int = 256,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Cross-pool length-sorted batched pairwise scoring (bit-identical to per-pool `predict_pool`)."""
        n_pools = len(questions)
        if n_pools == 0:
            return []
        _sync_cuda(self._inner.device)
        t0 = time.perf_counter()

        flat_pairs: List[Tuple[int, int, str, str]] = []
        for pi, (q, cands) in enumerate(zip(questions, candidates_list)):
            q_s = str(q)
            for ci, c in enumerate(cands):
                flat_pairs.append((pi, ci, q_s, str(c)))

        scores_by_pool: List[List[float]] = [[0.0] * len(cands) for cands in candidates_list]
        probs_by_pool: List[List[float]] = [[0.0] * len(cands) for cands in candidates_list]

        if flat_pairs:
            # Sort globally by approximate length to minimize padding within each `pair_batch_size` chunk
            order = sorted(range(len(flat_pairs)), key=lambda idx: (len(flat_pairs[idx][2]) + len(flat_pairs[idx][3]), idx))
            bsz = max(1, int(pair_batch_size))
            tok = self._inner.tok
            mdl = self._inner.model
            dev = self._inner.device
            max_len = self._inner.max_length
            for st in range(0, len(order), bsz):
                chunk_idx = order[st : st + bsz]
                pairs_c = [[flat_pairs[i][2], flat_pairs[i][3]] for i in chunk_idx]
                enc = tok(
                    pairs_c,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                ).to(dev)
                logits = mdl(**enc, return_dict=True).logits.view(-1).float()
                pr = torch.sigmoid(logits)
                sc_list = logits.cpu().tolist()
                pr_list = pr.cpu().tolist()
                for orig_i, sc_v, pr_v in zip(chunk_idx, sc_list, pr_list):
                    pi, ci, _, _ = flat_pairs[orig_i]
                    scores_by_pool[pi][ci] = float(sc_v)
                    probs_by_pool[pi][ci] = float(pr_v)

        _sync_cuda(self._inner.device)
        per_pool_ms = round(1000.0 * (time.perf_counter() - t0) / max(1, n_pools), 3)
        return [
            {
                "scores": sc,
                "probs": pr,
                "raw_probs": pr,
                "selected_dynamic": None,
                "p_sufficient": None,
                "bridge_terms": [],
                "spans": [],
                "latency_ms": per_pool_ms,
            }
            for sc, pr in zip(scores_by_pool, probs_by_pool)
        ]


# ---------------------------------------------------------------------------
# 3. Qwen/Qwen3-Reranker-4B (Official `"yes"/"no"` Token-Logit Reranker)
# ---------------------------------------------------------------------------

QWEN3_RERANKER_PREFIX = (
    '<|im_start|>system\n'
    'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    '<|im_start|>user\n'
)
QWEN3_RERANKER_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN3_RERANKER_DEFAULT_INSTRUCT = "Given a web search query, retrieve relevant passages that answer the query"


class Qwen3Reranker4BPredictor:
    """Faithful `Qwen/Qwen3-Reranker-4B` pairwise causal-LM `"yes"/"no"` reranker.

    Matches the exact official HF model card prompt, prefix/suffix tokenization, and
    `softmax([logit("no"), logit("yes")])[1]` scoring, batching cleanly across `d=20, 50, 100`.
    """

    name = "qwen3_reranker_4b"
    is_pairwise = True

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Reranker-4B",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 1024,
        batch_size: int = 20,
        instruction: str = QWEN3_RERANKER_DEFAULT_INSTRUCT,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = resolve_model_id(str(model_id))
        self.device = torch.device(device)
        self.max_length = int(max_length)
        self.batch_size = max(1, int(batch_size))
        self.instruction = str(instruction)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)

        self.tok = AutoTokenizer.from_pretrained(self.model_id, padding_side="left", local_files_only=offline)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

        self.token_false_id = int(self.tok.convert_tokens_to_ids("no"))
        self.token_true_id = int(self.tok.convert_tokens_to_ids("yes"))
        self.prefix_tokens = self.tok.encode(QWEN3_RERANKER_PREFIX, add_special_tokens=False)
        self.suffix_tokens = self.tok.encode(QWEN3_RERANKER_SUFFIX, add_special_tokens=False)
        self._body_max_len = max(64, self.max_length - len(self.prefix_tokens) - len(self.suffix_tokens))

        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=dtype,
                attn_implementation="sdpa",
                local_files_only=offline,
            )
            .to(self.device)
            .eval()
        )
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _encode_pairs(self, question: str, docs: Sequence[str]) -> Dict[str, torch.Tensor]:
        pairs = [f"<Instruct>: {self.instruction}\n<Query>: {question}\n<Document>: {d}" for d in docs]
        raw = self.tok(
            pairs,
            padding=False,
            truncation=True,
            return_attention_mask=False,
            max_length=self._body_max_len,
            add_special_tokens=False,
        )["input_ids"]
        seqs = [self.prefix_tokens + ids + self.suffix_tokens for ids in raw]
        max_l = max(len(s) for s in seqs)
        pad_id = int(self.tok.pad_token_id)
        input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long, device=self.device)
        attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=self.device)
        for i, s in enumerate(seqs):
            L = len(s)
            input_ids[i, max_l - L :] = torch.tensor(s, dtype=torch.long, device=self.device)
            attn_mask[i, max_l - L :] = 1
        return {"input_ids": input_ids, "attention_mask": attn_mask}

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if not candidates:
            return {"scores": [], "probs": [], "p_sufficient": None, "bridge_terms": [], "spans": [], "latency_ms": 0.0}
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        scores: List[float] = []
        probs: List[float] = []
        for st in range(0, len(candidates), self.batch_size):
            batch_docs = candidates[st : st + self.batch_size]
            enc = self._encode_pairs(question, batch_docs)
            out = self.model(**enc, use_cache=False, logits_to_keep=1, return_dict=True)
            last_logits = out.logits[:, -1, :].float()
            t_vec = last_logits[:, self.token_true_id]
            f_vec = last_logits[:, self.token_false_id]
            stacked = torch.stack([f_vec, t_vec], dim=1)
            log_p = F.log_softmax(stacked, dim=1)
            probs.extend(log_p[:, 1].exp().cpu().tolist())
            scores.extend((t_vec - f_vec).cpu().tolist())
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": [float(s) for s in scores],
            "probs": [float(p) for p in probs],
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": round(float(ms), 3),
        }

    @torch.inference_mode()
    def predict_pool_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[str]],
        pair_batch_size: int = 128,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Cross-pool globally length-sorted batched pairwise scoring (bit-identical to `predict_pool`)."""
        n_pools = len(questions)
        if n_pools == 0:
            return []
        _sync_cuda(self.device)
        t0 = time.perf_counter()

        flat_meta: List[Tuple[int, int]] = []
        flat_texts: List[str] = []
        for pi, (q, cands) in enumerate(zip(questions, candidates_list)):
            for ci, d in enumerate(cands):
                flat_meta.append((pi, ci))
                flat_texts.append(f"<Instruct>: {self.instruction}\n<Query>: {q}\n<Document>: {d}")

        scores_by_pool: List[List[float]] = [[0.0] * len(cands) for cands in candidates_list]
        probs_by_pool: List[List[float]] = [[0.0] * len(cands) for cands in candidates_list]

        if flat_texts:
            # Batch-tokenize all bodies cleanly in chunks, then sort globally by exact token length
            all_seqs: List[List[int]] = []
            tok_chunk = 2048
            for st in range(0, len(flat_texts), tok_chunk):
                raw = self.tok(
                    flat_texts[st : st + tok_chunk],
                    padding=False,
                    truncation=True,
                    return_attention_mask=False,
                    max_length=self._body_max_len,
                    add_special_tokens=False,
                )["input_ids"]
                for ids in raw:
                    all_seqs.append(self.prefix_tokens + ids + self.suffix_tokens)

            order = sorted(range(len(all_seqs)), key=lambda idx: (len(all_seqs[idx]), idx))
            pad_id = int(self.tok.pad_token_id)
            bsz = max(1, int(pair_batch_size))
            for st in range(0, len(order), bsz):
                chunk_idx = order[st : st + bsz]
                chunk_seqs = [all_seqs[i] for i in chunk_idx]
                max_l = max(len(s) for s in chunk_seqs)
                input_ids = torch.full((len(chunk_seqs), max_l), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((len(chunk_seqs), max_l), dtype=torch.long, device=self.device)
                for row_i, s in enumerate(chunk_seqs):
                    L = len(s)
                    input_ids[row_i, max_l - L :] = torch.tensor(s, dtype=torch.long, device=self.device)
                    attn_mask[row_i, max_l - L :] = 1
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    use_cache=False,
                    logits_to_keep=1,
                    return_dict=True,
                )
                last_logits = out.logits[:, -1, :].float()
                t_vec = last_logits[:, self.token_true_id]
                f_vec = last_logits[:, self.token_false_id]
                stacked = torch.stack([f_vec, t_vec], dim=1)
                pr_list = F.log_softmax(stacked, dim=1)[:, 1].exp().cpu().tolist()
                sc_list = (t_vec - f_vec).cpu().tolist()
                for orig_i, sc_v, pr_v in zip(chunk_idx, sc_list, pr_list):
                    pi, ci = flat_meta[orig_i]
                    scores_by_pool[pi][ci] = float(sc_v)
                    probs_by_pool[pi][ci] = float(pr_v)

        _sync_cuda(self.device)
        per_pool_ms = round(1000.0 * (time.perf_counter() - t0) / max(1, n_pools), 3)
        return [
            {
                "scores": sc,
                "probs": pr,
                "selected_dynamic": None,
                "p_sufficient": None,
                "bridge_terms": [],
                "spans": [],
                "latency_ms": per_pool_ms,
            }
            for sc, pr in zip(scores_by_pool, probs_by_pool)
        ]


# ---------------------------------------------------------------------------
# 4. quicktensor/blockrank-msmarco-mistral-7b (BlockRank-7B, NeurIPS 2025)
# ---------------------------------------------------------------------------

BLOCKRANK_MISTRAL_INSTR = (
    "You will be given a query and a list of documents. Each document will be formatted as "
    "ID: <id> | CONTENT: <content> | END ID: <id>. You need to read carefully and understand "
    "all of them and your goal is to find all document(s) from the list that can help answer the query."
)


def build_blockrank_mistral_inputs(
    question: str,
    candidates: Sequence[str],
    tokenizer: Any,
    max_doc_tokens: int = 288,
) -> Tuple[List[int], List[Tuple[int, int]], Tuple[int, int], Tuple[int, int]]:
    """Construct exact BlockRank-Mistral-7B token sequence and block spans `(instr, docs, query_end)`.

    Matches `nilesh2797/BlockRank` `format_ranking_prompt_mistral` + `create_conversation_format_mistral`
    with final assistant prefix `[/INST] Final Answer: \\n[`.
    """
    bos_ids = [int(tokenizer.bos_token_id)] if tokenizer.bos_token_id is not None else []
    instr_text = f"[INST] {BLOCKRANK_MISTRAL_INSTR}\nQuery: {question}\n\nDocuments:"
    instr_ids = bos_ids + tokenizer.encode(instr_text, add_special_tokens=False)

    all_ids: List[int] = list(instr_ids)
    instr_span = (0, len(all_ids))
    doc_spans: List[Tuple[int, int]] = []

    for ci, doc in enumerate(candidates):
        prefix_c = f"\nID: {ci} | CONTENT: "
        suffix_c = f" | END ID: {ci}"
        p_ids = tokenizer.encode(prefix_c, add_special_tokens=False)
        s_ids = tokenizer.encode(suffix_c, add_special_tokens=False)
        body_budget = max(16, int(max_doc_tokens) - len(p_ids) - len(s_ids))
        b_ids = tokenizer.encode(str(doc).strip(), add_special_tokens=False)[:body_budget]
        st = len(all_ids)
        all_ids.extend(p_ids)
        all_ids.extend(b_ids)
        all_ids.extend(s_ids)
        doc_spans.append((st, len(all_ids)))

    final_text = (
        "\n====== Now let's start! ======\n"
        "Which document is most relevant to answer the query? Print out the ID of the document.\n"
        f"Query: {question}\n"
        "The following document(s) can help answer the query:[/INST] Final Answer: \n["
    )
    q_st = len(all_ids)
    all_ids.extend(tokenizer.encode(final_text, add_special_tokens=False))
    query_span = (q_st, len(all_ids))
    return all_ids, doc_spans, instr_span, query_span


def build_blockrank_4d_mask(
    seq_len: int,
    instr_span: Tuple[int, int],
    doc_spans: Sequence[Tuple[int, int]],
    query_span: Tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build exact `[1, 1, L, L]` BlockRank structured block-sparse causal attention mask:
      - Block 0 (instruction): causal self-attention only
      - Blocks 1..K (documents): attend to Block 0 + causal self-attention within own block (0 cross-doc!)
      - Block K+1 (query + `[` completion prefix): attend to ALL previous blocks + causal self-attention
    """
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((seq_len, seq_len), neg_inf, dtype=dtype, device=device)

    i0, i1 = instr_span
    il = i1 - i0
    if il > 0:
        tri = torch.tril(torch.ones((il, il), dtype=torch.bool, device=device))
        mask[i0:i1, i0:i1] = torch.where(tri, torch.zeros((), dtype=dtype, device=device), neg_inf)

    for s, e in doc_spans:
        dl = e - s
        if dl <= 0:
            continue
        if il > 0:
            mask[s:e, i0:i1] = 0.0
        tri = torch.tril(torch.ones((dl, dl), dtype=torch.bool, device=device))
        mask[s:e, s:e] = torch.where(tri, torch.zeros((), dtype=dtype, device=device), neg_inf)

    q0, q1 = query_span
    ql = q1 - q0
    if ql > 0:
        if q0 > 0:
            mask[q0:q1, :q0] = 0.0
        tri = torch.tril(torch.ones((ql, ql), dtype=torch.bool, device=device))
        mask[q0:q1, q0:q1] = torch.where(tri, torch.zeros((), dtype=dtype, device=device), neg_inf)

    return mask.unsqueeze(0).unsqueeze(0)


def build_blockrank_position_ids(
    seq_len: int,
    instr_span: Tuple[int, int],
    doc_spans: Sequence[Tuple[int, int]],
    query_span: Tuple[int, int],
    device: torch.device,
    permutation_invariant_pos: bool = True,
    query_pos_offset: int = 16384,
) -> torch.Tensor:
    """Build exact `[1, L]` BlockRank `position_ids` matching `nilesh2797/BlockRank/src/blockrank/dataset.py:257-265`.

    When `permutation_invariant_pos=True` (author default):
      - Block 0 (instruction, len `L_0`): `0 .. L_0 - 1`
      - Blocks `1..K` (each document `c`, len `L_c`): `L_0 .. L_0 + L_c - 1` (reset per document block!)
      - Block `K+1` (query + `[` completion prefix, len `L_q`): `query_pos_offset .. query_pos_offset + L_q - 1` (`16384 + ...`)
    When `permutation_invariant_pos=False`:
      - Monotonic `0 .. L - 1`.
    """
    if not permutation_invariant_pos:
        return torch.arange(seq_len, dtype=torch.long, device=device).unsqueeze(0)
    pos = torch.zeros(seq_len, dtype=torch.long, device=device)
    i0, i1 = instr_span
    il = max(0, i1 - i0)
    if il > 0:
        pos[i0:i1] = torch.arange(il, dtype=torch.long, device=device)
    for s, e in doc_spans:
        dl = max(0, e - s)
        if dl > 0:
            pos[s:e] = torch.arange(il, il + dl, dtype=torch.long, device=device)
    q0, q1 = query_span
    ql = max(0, q1 - q0)
    if ql > 0:
        pos[q0:q1] = torch.arange(query_pos_offset, query_pos_offset + ql, dtype=torch.long, device=device)
    return pos.unsqueeze(0)


class BlockRank7BPredictor:
    """Faithful zero-decode `quicktensor/blockrank-msmarco-mistral-7b` (`BlockRank-7B`, NeurIPS 2025).

    Loads exact layers `0..20` (`aux_layer_idx = 20` per checkpoint `train_config.yaml`) via native
    `MistralModel` + SDPA, applies the exact BlockRank block-sparse causal mask AND BlockRank's
    `permutation_invariant_pos=True` position IDs (`Block 0: 0..L_0-1`, `Doc_c: L_0..L_0+L_c-1`,
    `Query: 16384..16384+L_q-1` per `nilesh2797/BlockRank/src/blockrank/dataset.py:257-265`), and
    extracts attention mass at layer 20 from the `[` bracket token (exact `losses.py` default) or
    query-span tokens summed over each document block & averaged across all 32 attention heads.
    """

    name = "blockrank_7b"
    is_pairwise = False

    def __init__(
        self,
        model_id: str = "quicktensor/blockrank-msmarco-mistral-7b",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        aux_layer_idx: int = 20,
        max_doc_tokens: int = 288,
        permutation_invariant_pos: bool = True,
        query_pos_offset: int = 16384,
        query_attn_mode: str = "bracket",
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoConfig, AutoTokenizer, MistralModel

        if query_attn_mode not in ("bracket", "query_span"):
            raise ValueError(f"Unsupported query_attn_mode={query_attn_mode}; expected 'bracket' or 'query_span'")
        self.model_id = resolve_model_id(str(model_id))
        self.device = torch.device(device)
        self.dtype = dtype
        self.aux_layer_idx = int(aux_layer_idx)
        self.max_doc_tokens = int(max_doc_tokens)
        self.permutation_invariant_pos = bool(permutation_invariant_pos)
        self.query_pos_offset = int(query_pos_offset)
        self.query_attn_mode = str(query_attn_mode)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)

        cfg = AutoConfig.from_pretrained(self.model_id, local_files_only=offline)
        # Truncate cleanly at `aux_layer_idx + 1` (layers 0..20) — zero-decode attention needs nothing after layer 20!
        cfg.num_hidden_layers = min(int(cfg.num_hidden_layers), self.aux_layer_idx + 1)
        cfg.use_cache = False
        self.tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=offline)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"

        self.model = (
            MistralModel.from_pretrained(
                self.model_id,
                config=cfg,
                dtype=dtype,
                attn_implementation="sdpa",
                local_files_only=offline,
            )
            .to(self.device)
            .eval()
        )
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._head_dim = int(getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads))
        self._scale = 1.0 / math.sqrt(float(self._head_dim))

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        from transformers.models.mistral.modeling_mistral import apply_rotary_pos_emb, repeat_kv

        if not candidates:
            return {"scores": [], "probs": [], "p_sufficient": None, "bridge_terms": [], "spans": [], "latency_ms": 0.0}

        all_ids, doc_spans, instr_span, query_span = build_blockrank_mistral_inputs(
            question=question,
            candidates=candidates,
            tokenizer=self.tok,
            max_doc_tokens=self.max_doc_tokens,
        )
        seq_len = len(all_ids)
        input_ids = torch.tensor([all_ids], dtype=torch.long, device=self.device)
        mask_4d = build_blockrank_4d_mask(
            seq_len=seq_len,
            instr_span=instr_span,
            doc_spans=doc_spans,
            query_span=query_span,
            device=self.device,
            dtype=self.dtype,
        )
        pos_ids = build_blockrank_position_ids(
            seq_len=seq_len,
            instr_span=instr_span,
            doc_spans=doc_spans,
            query_span=query_span,
            device=self.device,
            permutation_invariant_pos=getattr(self, "permutation_invariant_pos", True),
            query_pos_offset=getattr(self, "query_pos_offset", 16384),
        )

        captured_scores: List[torch.Tensor] = []
        attn_mod = self.model.layers[self.aux_layer_idx].self_attn
        q_mode = getattr(self, "query_attn_mode", "bracket")
        q0, q1 = query_span

        def _pre_hook(_mod, args, hook_kwargs):
            hs = args[0] if len(args) > 0 else hook_kwargs["hidden_states"]
            pos_emb = args[1] if len(args) > 1 else hook_kwargs["position_embeddings"]
            bsz, q_len, _ = hs.shape
            n_h = attn_mod.config.num_attention_heads
            n_kv = attn_mod.config.num_key_value_heads
            d_h = self._head_dim

            q_all = attn_mod.q_proj(hs).view(bsz, q_len, n_h, d_h).transpose(1, 2)
            k_all = attn_mod.k_proj(hs).view(bsz, q_len, n_kv, d_h).transpose(1, 2)
            cos, sin = pos_emb
            q_all, k_all = apply_rotary_pos_emb(q_all, k_all, cos, sin)
            k_exp = repeat_kv(k_all, attn_mod.num_key_value_groups)

            k_f = k_exp.float()  # [1, H, L, D]
            if q_mode == "query_span" and q1 > q0:
                q_sel = q_all[:, :, q0:q1, :].float()  # [1, H, Ql, D]
                attn_logits = torch.matmul(q_sel * self._scale, k_f.transpose(-1, -2))  # [1, H, Ql, L]
                q_pos_rel = torch.arange(q0, q1, device=attn_logits.device).unsqueeze(1)
                k_pos_rel = torch.arange(q_len, device=attn_logits.device).unsqueeze(0)
                attn_logits = attn_logits.masked_fill(k_pos_rel > q_pos_rel, -1e9)
                attn_w = torch.softmax(attn_logits, dim=-1).mean(dim=2).squeeze(0)  # [H, L]
            else:
                # Exact `losses.py` bracket `[` token position (`seq_len - 1`)
                q_last = q_all[:, :, -1:, :].float()  # [1, H, 1, D]
                attn_logits = torch.matmul(q_last * self._scale, k_f.transpose(-1, -2)).squeeze(2)  # [1, H, L]
                attn_w = torch.softmax(attn_logits, dim=-1).squeeze(0)  # [H, L]

            doc_sc = torch.stack(
                [
                    attn_w[:, s:e].sum(dim=-1).mean() if e > s else torch.zeros((), device=attn_w.device)
                    for s, e in doc_spans
                ],
                dim=0,
            )  # [K]
            captured_scores.append(doc_sc)

        hook = attn_mod.register_forward_pre_hook(_pre_hook, with_kwargs=True)
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        try:
            _ = self.model(input_ids=input_ids, attention_mask=mask_4d, position_ids=pos_ids, use_cache=False)
        finally:
            hook.remove()
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)

        scores = [float(x) for x in captured_scores[0].detach().cpu().tolist()]
        return {
            "scores": scores,
            "probs": _minmax_probs(scores),
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": round(float(ms), 3),
        }


# ---------------------------------------------------------------------------
# 5. liuwenhan/reasonrank-7B (ReasonRank-7B, ACL 2026 RL Reasoning Reranker)
# ---------------------------------------------------------------------------

REASONRANK_SYSTEM_PROMPT = (
    "You are RankLLM, an intelligent assistant that can rank passages based on their relevance to the query. "
    "Given a query and a passage list, you first thinks about the reasoning process in the mind and then "
    "provides the answer (i.e., the reranked passage list). The reasoning process and answer are enclosed "
    "within <think> </think> and <answer> </answer> tags, respectively, i.e., "
    "<think> reasoning process here </think> <answer> answer here </answer>."
)


def parse_reasonrank_output_with_status(text: str, n_docs: int) -> Tuple[List[int], bool]:
    """Parse `<answer>[i] > [j] ...</answer>` into `(order_0idx, answer_parse_ok)`.

    `answer_parse_ok` is True iff `<answer>...</answer>` matched AND yielded `>= 1` valid `[idx]` in `1..n_docs`.
    """
    ans_m = re.findall(r"<answer>(.*?)</answer>", str(text), flags=re.IGNORECASE | re.DOTALL)
    valid_from_answer = False
    if ans_m:
        ans_nums = [int(x) - 1 for x in re.findall(r"\[(\d+)\]", ans_m[-1])]
        valid_ans = [idx for idx in ans_nums if 0 <= idx < n_docs]
        valid_from_answer = len(valid_ans) >= 1
        nums = ans_nums if valid_ans else [int(x) - 1 for x in re.findall(r"\[(\d+)\]", str(text))]
    else:
        nums = [int(x) - 1 for x in re.findall(r"\[(\d+)\]", str(text))]
    seen: set[int] = set()
    order: List[int] = []
    for idx in nums:
        if 0 <= idx < n_docs and idx not in seen:
            seen.add(idx)
            order.append(idx)
    for idx in range(n_docs):
        if idx not in seen:
            order.append(idx)
    return order, valid_from_answer


def parse_reasonrank_output(text: str, n_docs: int) -> List[int]:
    """Parse `<answer>[i] > [j] ...</answer>` into a complete 0-indexed permutation of `0..n_docs-1`."""
    order, _ = parse_reasonrank_output_with_status(text, n_docs)
    return order


class ReasonRank7BPredictor:
    """Faithful `liuwenhan/reasonrank-7B` (`Qwen2.5-7B` RL reasoning listwise reranker, ACL 2026).

    For `d <= window_size` (default `20`), performs a single listwise reasoning pass.
    For `d > window_size` (e.g. `d = 50`), performs standard RankLLM right-to-left sliding-window
    bubbling (`window_size=20, step=10`) so top passages rise cleanly to the front!
    Defaults to `max_new_tokens=3072` so `<think>...</think>` never truncates before `<answer>`.
    """

    name = "reasonrank_7b"
    is_pairwise = False

    def __init__(
        self,
        model_id: str = "liuwenhan/reasonrank-7B",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_new_tokens: int = 3072,
        max_doc_words: int = 150,
        window_size: int = 20,
        window_step: int = 10,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = resolve_model_id(str(model_id))
        self.device = torch.device(device)
        self.max_new_tokens = int(max_new_tokens)
        self.max_doc_words = int(max_doc_words)
        self.window_size = int(window_size)
        self.window_step = int(window_step)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)

        self.tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=offline)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                self.model_id,
                dtype=dtype,
                attn_implementation="sdpa",
                local_files_only=offline,
            )
            .to(self.device)
            .eval()
        )
        for p in self.model.parameters():
            p.requires_grad_(False)

    def _build_window_prompt(self, question: str, docs: Sequence[str]) -> str:
        num = len(docs)
        lines = [
            f"I will provide you with {num} passages, each indicated by a numerical identifier []. "
            f"Rank the passages based on their relevance to the search query: {question}.\n"
        ]
        for i, d in enumerate(docs, start=1):
            snip = " ".join(str(d).split()[: self.max_doc_words])
            lines.append(f"[{i}] {snip}")
        lines.append(
            f"\nSearch Query: {question}.\n"
            f"Rank the {num} passages above based on their relevance to the search query. "
            "All the passages should be included and listed using identifiers, in descending order of relevance. "
            "The format of the answer should be [] > [], e.g., [2] > [1]."
        )
        messages = [
            {"role": "system", "content": REASONRANK_SYSTEM_PROMPT},
            {"role": "user", "content": "\n".join(lines)},
        ]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def _rank_window(self, question: str, docs: Sequence[str]) -> Tuple[List[int], bool]:
        prompt = self._build_window_prompt(question, docs)
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        in_len = int(enc["input_ids"].shape[1])
        out_ids = self.model.generate(
            **enc,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            pad_token_id=int(self.tok.pad_token_id),
        )
        gen_text = self.tok.decode(out_ids[0, in_len:], skip_special_tokens=True)
        return parse_reasonrank_output_with_status(gen_text, len(docs))

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        n = len(candidates)
        if n == 0:
            return {
                "scores": [],
                "probs": [],
                "p_sufficient": None,
                "bridge_terms": [],
                "spans": [],
                "answer_parse_ok": True,
                "window_answer_parse_rate": 1.0,
                "latency_ms": 0.0,
            }

        _sync_cuda(self.device)
        t0 = time.perf_counter()
        cur_order = list(range(n))
        win_ok: List[bool] = []
        if n <= self.window_size:
            local_ord, ok = self._rank_window(question, candidates)
            cur_order = [cur_order[i] for i in local_ord]
            win_ok.append(ok)
        else:
            # Standard RankLLM right-to-left sliding window bubbling
            end = n
            while end > 0:
                start = max(0, end - self.window_size)
                win_indices = cur_order[start:end]
                win_docs = [candidates[i] for i in win_indices]
                local_ord, ok = self._rank_window(question, win_docs)
                cur_order[start:end] = [win_indices[i] for i in local_ord]
                win_ok.append(ok)
                if start == 0:
                    break
                end = max(self.window_size, end - self.window_step)
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)

        scores = [0.0] * n
        for rank_pos, orig_idx in enumerate(cur_order):
            scores[orig_idx] = float(n - rank_pos) / float(n)
        parse_rate = float(sum(1 for x in win_ok if x)) / float(max(1, len(win_ok)))
        return {
            "scores": scores,
            "probs": _minmax_probs(scores),
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "answer_parse_ok": bool(win_ok and all(win_ok)),
            "window_answer_parse_rate": round(parse_rate, 6),
            "latency_ms": round(float(ms), 3),
        }

    @torch.inference_mode()
    def _rank_windows_batched(
        self,
        questions: Sequence[str],
        docs_list: Sequence[Sequence[str]],
        batch_size: int = 32,
    ) -> Tuple[List[List[int]], List[bool]]:
        """Left-padded, length-sorted batched greedy listwise generation across `N` windows."""
        n_items = len(questions)
        if n_items == 0:
            return [], []
        self.tok.padding_side = "left"
        prompts = [self._build_window_prompt(q, docs) for q, docs in zip(questions, docs_list)]
        raw_ids = self.tok(prompts, add_special_tokens=False, padding=False)["input_ids"]
        order = sorted(range(n_items), key=lambda idx: (len(raw_ids[idx]), idx))
        pad_id = int(self.tok.pad_token_id)
        bsz = max(1, int(batch_size))
        results: List[List[int]] = [[] for _ in range(n_items)]
        parse_oks: List[bool] = [False] * n_items

        for st in range(0, n_items, bsz):
            chunk_idx = order[st : st + bsz]
            chunk_ids = [raw_ids[i] for i in chunk_idx]
            max_l = max(len(s) for s in chunk_ids)
            input_ids = torch.full((len(chunk_ids), max_l), pad_id, dtype=torch.long, device=self.device)
            attn_mask = torch.zeros((len(chunk_ids), max_l), dtype=torch.long, device=self.device)
            for row_i, s in enumerate(chunk_ids):
                L = len(s)
                input_ids[row_i, max_l - L :] = torch.tensor(s, dtype=torch.long, device=self.device)
                attn_mask[row_i, max_l - L :] = 1
            out_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_id,
            )
            gen_slice = out_ids[:, max_l:]
            decoded = self.tok.batch_decode(gen_slice, skip_special_tokens=True)
            for orig_i, gen_text in zip(chunk_idx, decoded):
                ord_i, ok_i = parse_reasonrank_output_with_status(gen_text, len(docs_list[orig_i]))
                results[orig_i] = ord_i
                parse_oks[orig_i] = ok_i
        return results, parse_oks

    @torch.inference_mode()
    def predict_pool_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[str]],
        batch_size: int = 32,
        **kwargs: Any,
    ) -> List[Dict[str, Any]]:
        """Cross-pool batched ReasonRank-7B with synchronous sliding windows for `d > window_size`."""
        n_pools = len(questions)
        if n_pools == 0:
            return []
        _sync_cuda(self.device)
        t0 = time.perf_counter()

        cur_orders: List[List[int]] = [list(range(len(cands))) for cands in candidates_list]
        win_ok_by_pool: List[List[bool]] = [[] for _ in range(n_pools)]

        by_len: Dict[int, List[int]] = {}
        for pi, cands in enumerate(candidates_list):
            if len(cands) > 0:
                by_len.setdefault(len(cands), []).append(pi)

        for n_docs, pool_indices in by_len.items():
            if n_docs <= self.window_size:
                win_qs = [questions[pi] for pi in pool_indices]
                win_docs = [candidates_list[pi] for pi in pool_indices]
                local_ords, oks = self._rank_windows_batched(win_qs, win_docs, batch_size=batch_size)
                for pi, lo, ok in zip(pool_indices, local_ords, oks):
                    cur_orders[pi] = [cur_orders[pi][i] for i in lo]
                    win_ok_by_pool[pi].append(ok)
            else:
                end = n_docs
                while end > 0:
                    start = max(0, end - self.window_size)
                    win_qs = [questions[pi] for pi in pool_indices]
                    win_docs = [
                        [candidates_list[pi][idx] for idx in cur_orders[pi][start:end]]
                        for pi in pool_indices
                    ]
                    local_ords, oks = self._rank_windows_batched(win_qs, win_docs, batch_size=batch_size)
                    for pi, lo, ok in zip(pool_indices, local_ords, oks):
                        win_idx = cur_orders[pi][start:end]
                        cur_orders[pi][start:end] = [win_idx[i] for i in lo]
                        win_ok_by_pool[pi].append(ok)
                    if start == 0:
                        break
                    end = max(self.window_size, end - self.window_step)

        _sync_cuda(self.device)
        per_pool_ms = round(1000.0 * (time.perf_counter() - t0) / max(1, n_pools), 3)
        out_list: List[Dict[str, Any]] = []
        for pi, cands in enumerate(candidates_list):
            n = len(cands)
            scores = [0.0] * n
            for rank_pos, orig_idx in enumerate(cur_orders[pi]):
                scores[orig_idx] = float(n - rank_pos) / float(n)
            w_ok = win_ok_by_pool[pi]
            parse_rate = float(sum(1 for x in w_ok if x)) / float(max(1, len(w_ok))) if w_ok else 1.0
            out_list.append(
                {
                    "scores": scores,
                    "probs": _minmax_probs(scores),
                    "selected_dynamic": None,
                    "p_sufficient": None,
                    "bridge_terms": [],
                    "spans": [],
                    "answer_parse_ok": bool(not w_ok or all(w_ok)),
                    "window_answer_parse_rate": round(parse_rate, 6),
                    "latency_ms": per_pool_ms,
                }
            )
        return out_list


# ---------------------------------------------------------------------------
# Unified Factory
# ---------------------------------------------------------------------------

EXTERNAL_SOTA_ARMS = (
    "jina_v3_5",
    "jina_v3",
    "bge_v2_m3",
    "qrranker_4b",
    "qwen3_reranker_4b",
    "blockrank_7b",
    "reasonrank_7b",
)


def build_external_reranker(
    arm: str,
    device: str = "cuda:0",
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: Optional[bool] = None,
) -> Any:
    """Instantiate any external 2025–2026 SOTA reranker predictor by canonical arm name."""
    if arm == "jina_v3_5":
        return JinaRerankerV35Predictor("jinaai/jina-reranker-v3.5", device=device, dtype=dtype, local_files_only=local_files_only)
    if arm == "jina_v3":
        return JinaRerankerV35Predictor("jinaai/jina-reranker-v3", device=device, dtype=dtype, local_files_only=local_files_only)
    if arm == "bge_v2_m3":
        return BGERerankerV2M3ClosurePredictor(device=device, dtype=dtype, local_files_only=local_files_only)
    if arm == "qrranker_4b":
        return QRRanker4BPredictor(device=device, dtype=dtype)
    if arm == "qwen3_reranker_4b":
        return Qwen3Reranker4BPredictor(device=device, dtype=dtype, local_files_only=local_files_only)
    if arm == "blockrank_7b":
        return BlockRank7BPredictor(device=device, dtype=dtype, local_files_only=local_files_only)
    if arm == "reasonrank_7b":
        return ReasonRank7BPredictor(device=device, dtype=dtype, local_files_only=local_files_only)
    raise ValueError(f"Unknown external reranker arm: {arm} (supported: {EXTERNAL_SOTA_ARMS})")
