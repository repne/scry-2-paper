from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scry.config import resolve_model_id
from scry.data.bm25 import FastSparseBM25, score_pool_bm25
from scry.eval.answerer import is_offline_mode


def _sync_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class BM25PoolPredictor:
    name = "bm25"

    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        scores = score_pool_bm25(question, candidates)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": scores,
            "probs": None,
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }


class BGEM3PoolPredictor:
    name = "bge_m3"

    def __init__(
        self,
        model_id: str = "BAAI/bge-m3",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 512,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        resolved_id = resolve_model_id(model_id)
        self.model_id = resolved_id
        self.device = torch.device(device)
        self.max_length = int(max_length)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
        self.tok = AutoTokenizer.from_pretrained(resolved_id, local_files_only=offline)
        self.model = (
            AutoModel.from_pretrained(resolved_id, dtype=dtype, local_files_only=offline)
            .to(self.device)
            .eval()
        )

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 128,
        max_length: Optional[int] = None,
    ) -> np.ndarray:
        ml = int(max_length or self.max_length)
        embs: List[np.ndarray] = []
        for st in range(0, len(texts), batch_size):
            batch = list(texts[st : st + batch_size])
            enc = self.tok(
                batch,
                padding=True,
                truncation=True,
                max_length=ml,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc).last_hidden_state[:, 0]
            out = F.normalize(out.float(), p=2, dim=-1)
            embs.append(out.cpu().numpy())
        return np.vstack(embs) if embs else np.zeros((0, 1024), dtype=np.float32)

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        if not candidates:
            return {
                "scores": [],
                "probs": None,
                "selected_dynamic": None,
                "p_sufficient": None,
                "bridge_terms": [],
                "spans": [],
                "latency_ms": 0.0,
            }
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        all_texts = [question] + list(candidates)
        enc = self.tok(
            all_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        emb = F.normalize(self.model(**enc).last_hidden_state[:, 0].float(), p=2, dim=-1)
        sims = (emb[1:] @ emb[0]).cpu().tolist()
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": [float(s) for s in sims],
            "probs": None,
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }


class BGERerankerV2M3Predictor:
    name = "bge_reranker_v2_m3"

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_length: int = 512,
        batch_size: int = 20,
        compile_model: bool = False,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        resolved_id = resolve_model_id(model_id)
        self.model_id = resolved_id
        self.device = torch.device(device)
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
        self.tok = AutoTokenizer.from_pretrained(resolved_id, local_files_only=offline)
        self.model = (
            AutoModelForSequenceClassification.from_pretrained(resolved_id, dtype=dtype, local_files_only=offline)
            .to(self.device)
            .eval()
        )
        if compile_model:
            self.model = torch.compile(self.model, mode="default", dynamic=True)
            self.name = "bge_reranker_v2_m3_compiled"
        self.compile_model = bool(compile_model)

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        scores: List[float] = []
        raw_probs: List[float] = []
        n = len(candidates)
        pad_mult = 64 if self.compile_model else None
        for st in range(0, n, self.batch_size):
            chunk = list(candidates[st : st + self.batch_size])
            pairs = [[question, c] for c in chunk]
            enc = self.tok(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                pad_to_multiple_of=pad_mult,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc, return_dict=True).logits.view(-1).float()
            pr = torch.sigmoid(logits)
            scores.extend(logits.cpu().tolist())
            raw_probs.extend(pr.cpu().tolist())
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": [float(s) for s in scores],
            "probs": None,
            "raw_probs": [float(p) for p in raw_probs],
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }


class JinaRerankerV3Predictor:
    name = "jina_reranker_v3"

    def __init__(
        self,
        model_id: str = "jinaai/jina-reranker-v3",
        device: str = "cuda:0",
        dtype: torch.dtype = torch.bfloat16,
        max_doc_length: int = 512,
        compile_model: bool = False,
        local_files_only: Optional[bool] = None,
    ):
        from transformers import AutoModel, AutoTokenizer

        resolved_id = resolve_model_id(model_id)
        self.model_id = resolved_id
        self.device = torch.device(device)
        self.max_doc_length = int(max_doc_length)
        offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
        self.tok = AutoTokenizer.from_pretrained(resolved_id, trust_remote_code=True, local_files_only=offline)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.unk_token or self.tok.eos_token
        self.tok.padding_side = "left"
        self.model = (
            AutoModel.from_pretrained(
                resolved_id,
                dtype=dtype,
                trust_remote_code=True,
                local_files_only=offline,
            )
            .to(self.device)
            .eval()
        )
        self.model._tokenizer = self.tok
        self.model.lm_head = nn.Identity()
        self.compile_model = bool(compile_model)

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[str],
        bm25: Optional[FastSparseBM25] = None,
    ) -> Dict[str, Any]:
        if not candidates:
            return {
                "scores": [],
                "probs": None,
                "selected_dynamic": None,
                "p_sufficient": None,
                "bridge_terms": [],
                "spans": [],
                "latency_ms": 0.0,
            }
        _sync_cuda(self.device)
        t0 = time.perf_counter()
        res = self.model.rerank(
            question,
            list(candidates),
            top_n=len(candidates),
            max_doc_length=self.max_doc_length,
        )
        scores = [0.0] * len(candidates)
        for r in res:
            scores[int(r["index"])] = float(r["relevance_score"])
        _sync_cuda(self.device)
        ms = 1000.0 * (time.perf_counter() - t0)
        return {
            "scores": scores,
            "probs": None,
            "selected_dynamic": None,
            "p_sufficient": None,
            "bridge_terms": [],
            "spans": [],
            "latency_ms": ms,
        }
