"""Shared pool builders and qrel parsers for Scry 2.1 single- and multi-hop workflows."""

from __future__ import annotations

import ast
import csv
import hashlib
import heapq
import json
import math
import multiprocessing as mp
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from scry.config import resolve_split_manifest_path
from scry.data.bm25 import bm25_tokenize
from scry.data.open_corpus import format_passage, normalize_alnum_passage_key
from scry.data.pools import (
    load_2wiki_varcard_dev_pools,
    load_musique_dev_eval_pools,
    load_musique_dev_long_pools,
)
from scry.data.v21_locks import (
    assert_pool_v21_locks,
    namespace_v21_id,
    normalize_question_key,
)

_NQ_WORKER_STATE: Dict[str, Any] = {}


def _deterministic_rng(seed: int, key: str) -> random.Random:
    digest = hashlib.sha256(f"{int(seed)}::{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def parse_beir_qrels_tsv(qrels_path: Path) -> Dict[str, Dict[str, int]]:
    """Parse BEIR `qrels/test.tsv` (`query-id\\tcorpus-id\\tscore`) into `qid -> {doc_id: rel}`."""
    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            if line_no == 1 and parts[0].lower() in ("query-id", "query_id", "qid"):
                continue
            qid, doc_id, score_s = str(parts[0]), str(parts[1]), parts[2]
            sf = float(score_s)
            if not sf.is_integer():
                raise ValueError(f"Non-integer qrel score {score_s!r} at {qrels_path}:{line_no}")
            qrels.setdefault(qid, {})[doc_id] = int(sf)
    return qrels


def parse_trec_qrels_txt(qrels_path: Path) -> Dict[str, Dict[str, int]]:
    """Parse NIST TREC qrels (`qid iter doc_id rel`) retaining all graded labels."""
    qrels: Dict[str, Dict[str, int]] = {}
    with open(qrels_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 4:
                raise ValueError(f"Malformed TREC qrels line {line_no} in {qrels_path}: {raw!r}")
            qid, _it, doc_id, rel_s = str(parts[0]), parts[1], str(parts[2]), parts[3]
            qrels.setdefault(qid, {})[doc_id] = int(rel_s)
    return qrels


def load_dpr_nq_short_answers(csv_path: Path) -> Dict[str, List[str]]:
    """Parse DPR `nq-test.qa.csv` into `norm_question -> short_answer_aliases`."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing DPR NQ short-answer file: {csv_path}")
    mapping: Dict[str, List[str]] = {}
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                row = next(csv.reader([line]))
                if len(row) < 2:
                    continue
                q_raw, ans_raw = row[0], row[1]
            else:
                q_raw, ans_raw = parts[0], parts[1]
            nq = normalize_question_key(q_raw)
            if not nq:
                continue
            aliases: List[str] = []
            try:
                parsed = ast.literal_eval(ans_raw)
                if isinstance(parsed, (list, tuple)):
                    aliases = [str(a).strip() for a in parsed if str(a).strip()]
                elif isinstance(parsed, str) and parsed.strip():
                    aliases = [parsed.strip()]
            except Exception:
                try:
                    parsed = json.loads(ans_raw)
                    if isinstance(parsed, list):
                        aliases = [str(a).strip() for a in parsed if str(a).strip()]
                except Exception:
                    if ans_raw.strip():
                        aliases = [ans_raw.strip()]
            if aliases:
                if nq in mapping:
                    mapping[nq] = list(dict.fromkeys(mapping[nq] + aliases))
                else:
                    mapping[nq] = list(dict.fromkeys(aliases))
    return mapping


def _compute_file_byte_chunks(path: Path, n_chunks: int) -> List[Tuple[int, int]]:
    size = path.stat().st_size
    if size == 0:
        return []
    n_eff = max(1, int(n_chunks))
    step = size // n_eff
    bounds = [0]
    with open(path, "rb") as f:
        for i in range(1, n_eff):
            f.seek(i * step)
            f.readline()
            nxt = f.tell()
            if bounds[-1] < nxt < size:
                bounds.append(nxt)
    bounds.append(size)
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def _nq_pass1_init(corpus_path: str, q_vocab: Set[str]) -> None:
    _NQ_WORKER_STATE["corpus_path"] = corpus_path
    _NQ_WORKER_STATE["q_vocab"] = q_vocab


def _nq_pass1_worker(byte_range: Tuple[int, int]) -> Tuple[int, int, Dict[str, int]]:
    start, end = byte_range
    q_vocab: Set[str] = _NQ_WORKER_STATE["q_vocab"]
    n_docs = 0
    sum_dl = 0
    df: Dict[str, int] = {}
    with open(_NQ_WORKER_STATE["corpus_path"], "rb") as f:
        f.seek(start)
        while f.tell() < end:
            raw_b = f.readline()
            if not raw_b:
                break
            line = raw_b.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            row = json.loads(line)
            toks = bm25_tokenize(format_passage(row.get("title", ""), row.get("text", "")))
            n_docs += 1
            sum_dl += len(toks)
            for t in set(toks):
                if t in q_vocab:
                    df[t] = df.get(t, 0) + 1
    return n_docs, sum_dl, df


def _nq_pass2_init(
    corpus_path: str,
    idf_map: Dict[str, float],
    term_to_q: Dict[str, List[Tuple[int, float]]],
    n_queries: int,
    avgdl: float,
    k1: float,
    b: float,
    top_k: int,
) -> None:
    _NQ_WORKER_STATE.clear()
    _NQ_WORKER_STATE["corpus_path"] = corpus_path
    _NQ_WORKER_STATE["idf_map"] = idf_map
    _NQ_WORKER_STATE["term_to_q"] = term_to_q
    _NQ_WORKER_STATE["n_queries"] = n_queries
    _NQ_WORKER_STATE["avgdl"] = avgdl
    _NQ_WORKER_STATE["k1"] = k1
    _NQ_WORKER_STATE["b"] = b
    _NQ_WORKER_STATE["top_k"] = top_k


def _nq_pass2_worker(byte_range: Tuple[int, int]) -> List[List[Tuple[float, str, str, str]]]:
    """Score global Okapi BM25 on a byte chunk and maintain per-query top-K heaps."""
    start, end = byte_range
    idf_map: Dict[str, float] = _NQ_WORKER_STATE["idf_map"]
    term_to_q: Dict[str, List[Tuple[int, float]]] = _NQ_WORKER_STATE["term_to_q"]
    n_q: int = _NQ_WORKER_STATE["n_queries"]
    avgdl: float = _NQ_WORKER_STATE["avgdl"]
    k1: float = _NQ_WORKER_STATE["k1"]
    b: float = _NQ_WORKER_STATE["b"]
    top_k: int = _NQ_WORKER_STATE["top_k"]

    heaps: List[List[Tuple[float, str, str, str]]] = [[] for _ in range(n_q)]
    k1_plus_1 = k1 + 1.0
    one_minus_b = 1.0 - b
    b_over_avgdl = b / max(avgdl, 1e-12)

    with open(_NQ_WORKER_STATE["corpus_path"], "rb") as f:
        f.seek(start)
        while f.tell() < end:
            raw_b = f.readline()
            if not raw_b:
                break
            line = raw_b.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            row = json.loads(line)
            did = str(row["_id"])
            title = str(row.get("title", "")).strip()
            body = str(row.get("text", "")).strip()
            toks = bm25_tokenize(format_passage(title, body))
            dl = len(toks)
            if dl == 0:
                continue

            tf_q: Dict[str, int] = {}
            for tok in toks:
                if tok in idf_map:
                    tf_q[tok] = tf_q.get(tok, 0) + 1
            if not tf_q:
                continue

            norm_dl = k1 * (one_minus_b + b_over_avgdl * dl)
            q_acc: Dict[int, float] = {}
            for tok, tf in tf_q.items():
                contrib = idf_map[tok] * (tf * k1_plus_1) / (tf + norm_dl)
                for q_idx, q_wt in term_to_q[tok]:
                    q_acc[q_idx] = q_acc.get(q_idx, 0.0) + q_wt * contrib

            for q_idx, sc in q_acc.items():
                h = heaps[q_idx]
                item = (float(sc), did, title, body)
                if len(h) < top_k:
                    heapq.heappush(h, item)
                elif (item[0], item[1]) > (h[0][0], h[0][1]):
                    heapq.heapreplace(h, item)

    return heaps


def run_nq_global_bm25_top100(
    corpus_path: Path,
    queries: Sequence[Tuple[str, str]],
    top_k: int = 100,
    n_workers: int = 16,
    k1: float = 1.5,
    b: float = 0.75,
) -> Tuple[int, float, Dict[str, List[Dict[str, Any]]]]:
    """Two-pass multiprocessed Okapi BM25 over BEIR/nq `corpus.jsonl`."""
    t0 = time.time()
    n_q = len(queries)
    term_to_q: Dict[str, List[Tuple[int, float]]] = {}
    for q_idx, (_, q_text) in enumerate(queries):
        counts = Counter(bm25_tokenize(q_text))
        for tok, c in counts.items():
            term_to_q.setdefault(tok, []).append((q_idx, float(c)))
    q_vocab = set(term_to_q.keys())
    chunks = _compute_file_byte_chunks(corpus_path, n_workers)
    w_eff = min(max(1, int(n_workers)), len(chunks))

    print(
        f"[NQ BM25] Pass 1 over {corpus_path.name} ({len(chunks)} chunks, {w_eff} workers, "
        f"{n_q} queries, {len(q_vocab):,} vocab terms)...",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=w_eff, initializer=_nq_pass1_init, initargs=(str(corpus_path), q_vocab)) as pool:
        p1_res = pool.map(_nq_pass1_worker, chunks)

    n_total = sum(r[0] for r in p1_res)
    sum_dl = sum(r[1] for r in p1_res)
    avgdl = float(sum_dl) / max(1, n_total)
    df_global: Dict[str, int] = {}
    for _, _, d_part in p1_res:
        for tok, c in d_part.items():
            df_global[tok] = df_global.get(tok, 0) + c

    idf_map: Dict[str, float] = {
        tok: math.log(1.0 + (n_total - df_global.get(tok, 0) + 0.5) / (df_global.get(tok, 0) + 0.5))
        for tok in q_vocab
    }

    t1 = time.time()
    with ctx.Pool(
        processes=w_eff,
        initializer=_nq_pass2_init,
        initargs=(str(corpus_path), idf_map, term_to_q, n_q, avgdl, float(k1), float(b), int(top_k)),
    ) as pool:
        p2_res = pool.map(_nq_pass2_worker, chunks)

    merged_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    for q_idx, (raw_qid, _) in enumerate(queries):
        combined: List[Tuple[float, str, str, str]] = []
        for worker_heaps in p2_res:
            combined.extend(worker_heaps[q_idx])
        combined.sort(key=lambda x: (x[0], x[1]), reverse=True)
        merged_by_qid[raw_qid] = [
            {
                "doc_id": did,
                "bm25_rank": rank_i + 1,
                "bm25_score": float(sc),
                "title": title,
                "text": body,
                "formatted": format_passage(title, body),
            }
            for rank_i, (sc, did, title, body) in enumerate(combined[:top_k])
        ]

    print(
        f"[NQ BM25] Done in {time.time() - t0:.1f}s (Pass 2: {time.time() - t1:.1f}s, N={n_total:,}).",
        flush=True,
    )
    return n_total, avgdl, merged_by_qid


def rerank_bm25_pools_with_bgem3(
    bge_encoder: Any,
    queries_by_qid: Mapping[str, str],
    bm25_top100_by_qid: Mapping[str, Sequence[Mapping[str, Any]]],
    qids_ordered: Sequence[str],
    batch_size: int = 256,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, np.ndarray]]:
    """Rerank BM25 top-100 pools by `BAAI/bge-m3` cosine similarity, embedding unique docs once."""
    unique_doc_ids: List[str] = []
    unique_doc_texts: List[str] = []
    seen_docs: Set[str] = set()
    for qid in qids_ordered:
        for c in bm25_top100_by_qid[qid]:
            did = str(c["doc_id"])
            if did not in seen_docs:
                seen_docs.add(did)
                unique_doc_ids.append(did)
                unique_doc_texts.append(str(c["formatted"]))

    q_texts = [str(queries_by_qid[qid]) for qid in qids_ordered]
    q_embs = bge_encoder.encode_texts(q_texts, batch_size=batch_size, max_length=256)
    d_embs = bge_encoder.encode_texts(unique_doc_texts, batch_size=batch_size, max_length=512)
    doc_emb_map: Dict[str, np.ndarray] = {did: d_embs[i] for i, did in enumerate(unique_doc_ids)}

    reranked_by_qid: Dict[str, List[Dict[str, Any]]] = {}
    for qi, qid in enumerate(qids_ordered):
        qv = q_embs[qi]
        cands = bm25_top100_by_qid[qid]
        if not cands:
            reranked_by_qid[qid] = []
            continue
        c_mat = np.stack([doc_emb_map[str(c["doc_id"])] for c in cands], axis=0)
        sims = (c_mat @ qv).astype(np.float64)
        order = sorted(range(len(cands)), key=lambda i: (float(sims[i]), str(cands[i]["doc_id"])), reverse=True)
        out_cands: List[Dict[str, Any]] = []
        for rank_i, ci in enumerate(order):
            c = dict(cands[ci])
            c["bge_m3_score"] = float(sims[ci])
            c["bge_m3_rank"] = rank_i + 1
            out_cands.append(c)
        reranked_by_qid[qid] = out_cands

    return reranked_by_qid, doc_emb_map


def contains_short_answer_alias(text: str, aliases: Sequence[str]) -> bool:
    """Return True if any normalized short-answer alias appears as a token span inside `text`."""
    if not aliases:
        return False
    norm_txt = normalize_question_key(text)
    if not norm_txt:
        return False
    padded = f" {norm_txt} "
    for a in aliases:
        na = normalize_question_key(a)
        if na and f" {na} " in padded:
            return True
    return False


def build_1hop_pool_item(
    dataset: str,
    raw_qid: str,
    question: str,
    candidates: Sequence[Mapping[str, Any]],
    full_qrels: Mapping[str, int],
    depth: int,
    shuffle_seed: Optional[int] = None,
    dpr_aliases: Optional[Sequence[str]] = None,
    rel_thresh_mrr: int = 1,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a canonical 1-hop pool item (`d=50` unshuffled or `d=20` shuffled)."""
    item_id = namespace_v21_id(dataset, raw_qid)
    cands_out: List[Dict[str, Any]] = []
    for c in candidates[:depth]:
        did = str(c["doc_id"])
        qrel = int(full_qrels.get(did, 0))
        is_g = qrel > 0
        cands_out.append(
            {
                "cid": did,
                "doc_id": did,
                "title": str(c.get("title", "")),
                "text": str(c.get("text", c.get("formatted", ""))),
                "formatted": str(c["formatted"]),
                "is_gold": bool(is_g),
                "qrel": int(qrel),
                "hop_idx": 0 if is_g else None,
                "bm25_rank": int(c.get("bm25_rank", 0)),
                "bm25_score": float(c.get("bm25_score", 0.0)),
                "bge_m3_rank": int(c.get("bge_m3_rank", 0)),
                "bge_m3_score": float(c.get("bge_m3_score", 0.0)),
            }
        )

    if shuffle_seed is not None:
        _deterministic_rng(shuffle_seed, item_id).shuffle(cands_out)

    gold_indices = [i for i, c in enumerate(cands_out) if c["is_gold"]]
    has_ans = bool(dpr_aliases)
    aliases = list(dpr_aliases) if dpr_aliases else []
    meta = dict(extra_meta or {})
    meta.update(
        {
            "raw_qid": str(raw_qid),
            "source_dataset": str(dataset),
            "has_dpr_short_answer": bool(has_ans),
            "rel_thresh_mrr": int(rel_thresh_mrr),
            "pool_depth": int(len(cands_out)),
        }
    )
    return {
        "item_id": item_id,
        "dataset": str(dataset),
        "question": str(question),
        "answer": aliases[0] if aliases else "",
        "aliases": aliases,
        "has_dpr_short_answer": bool(has_ans),
        "n_hops": 1,
        "is_onehop": True,
        "sufficient": 1 if gold_indices else 0,
        "dropout_mode": "1hop_pos" if gold_indices else "1hop_empty",
        "gold_indices": gold_indices,
        "gold_hop_order": list(gold_indices),
        "full_qrels": {str(k): int(v) for k, v in sorted(full_qrels.items())},
        "candidates": cands_out,
        "meta": meta,
    }


def build_denoised_1hop_suff0_pool(
    intact_item: Mapping[str, Any],
    bm25_top100_cands: Sequence[Mapping[str, Any]],
    doc_emb_map: Mapping[str, np.ndarray],
    target_k: int = 20,
    cos_threshold: float = 0.75,
    shuffle_seed: int = 12345,
) -> Tuple[Dict[str, Any], bool]:
    """Build a denoised 1-hop insufficient (`suff=0`) pool by removing gold, clones, and near-duplicates."""
    item_id = str(intact_item["item_id"])
    full_qrels: Mapping[str, int] = intact_item["full_qrels"]
    aliases: Sequence[str] = intact_item.get("aliases") or []
    is_nq = str(intact_item["dataset"]) == "nq"

    gold_doc_ids = {str(d) for d, rel in full_qrels.items() if int(rel) > 0}
    gold_alnum_keys: Set[str] = set()
    gold_vecs: List[np.ndarray] = []

    for c in intact_item["candidates"]:
        did = str(c["doc_id"])
        if did in gold_doc_ids or c.get("is_gold"):
            gold_alnum_keys.add(normalize_alnum_passage_key(str(c["formatted"])))
            if did in doc_emb_map:
                gold_vecs.append(doc_emb_map[did])
    for c in bm25_top100_cands:
        did = str(c["doc_id"])
        if did in gold_doc_ids:
            gold_alnum_keys.add(normalize_alnum_passage_key(str(c["formatted"])))
            if did in doc_emb_map:
                gold_vecs.append(doc_emb_map[did])

    gold_mat = np.stack(gold_vecs, axis=0) if gold_vecs else None

    def _is_clean(cand: Mapping[str, Any], max_cos: Optional[float]) -> bool:
        did = str(cand["doc_id"])
        if did in gold_doc_ids or int(full_qrels.get(did, 0)) > 0:
            return False
        if normalize_alnum_passage_key(str(cand["formatted"])) in gold_alnum_keys:
            return False
        if is_nq and aliases and contains_short_answer_alias(str(cand["formatted"]), aliases):
            return False
        if max_cos is not None and gold_mat is not None and did in doc_emb_map:
            if float(np.max(gold_mat @ doc_emb_map[did])) >= max_cos:
                return False
        return True

    kept: List[Dict[str, Any]] = []
    seen_dids: Set[str] = set()
    seen_alnum: Set[str] = set()

    for c in intact_item["candidates"]:
        if not _is_clean(c, max_cos=None):
            continue
        did = str(c["doc_id"])
        ak = normalize_alnum_passage_key(str(c["formatted"]))
        if did in seen_dids or ak in seen_alnum:
            continue
        seen_dids.add(did)
        seen_alnum.add(ak)
        c_copy = dict(c)
        c_copy["is_gold"] = False
        c_copy["hop_idx"] = None
        kept.append(c_copy)

    rank31_100 = [c for c in bm25_top100_cands if int(c.get("bm25_rank", 0)) >= 31]
    rank31_100.sort(key=lambda c: int(c.get("bm25_rank", 0)))

    def _try_backfill(pool_src: Sequence[Mapping[str, Any]], max_cos: Optional[float]) -> None:
        for c in pool_src:
            if len(kept) >= target_k:
                break
            did = str(c["doc_id"])
            ak = normalize_alnum_passage_key(str(c["formatted"]))
            if did in seen_dids or ak in seen_alnum or not _is_clean(c, max_cos=max_cos):
                continue
            seen_dids.add(did)
            seen_alnum.add(ak)
            kept.append(
                {
                    "cid": did,
                    "doc_id": did,
                    "title": str(c.get("title", "")),
                    "text": str(c.get("text", c.get("formatted", ""))),
                    "formatted": str(c["formatted"]),
                    "is_gold": False,
                    "qrel": int(full_qrels.get(did, 0)),
                    "hop_idx": None,
                    "bm25_rank": int(c.get("bm25_rank", 0)),
                    "bm25_score": float(c.get("bm25_score", 0.0)),
                    "bge_m3_rank": int(c.get("bge_m3_rank", 0)),
                    "bge_m3_score": float(c.get("bge_m3_score", 0.0)),
                }
            )

    _try_backfill(rank31_100, max_cos=cos_threshold)
    relaxed = False
    if len(kept) < target_k:
        relaxed = True
        _try_backfill(rank31_100, max_cos=0.85)
    if len(kept) < target_k:
        _try_backfill(bm25_top100_cands, max_cos=None)

    kept = kept[:target_k]
    _deterministic_rng(shuffle_seed, f"suff0::{item_id}").shuffle(kept)

    out = dict(intact_item)
    out["candidates"] = kept
    out["gold_indices"] = []
    out["gold_hop_order"] = []
    out["sufficient"] = 0
    out["dropout_mode"] = "1hop_neg_denoised"
    meta = dict(intact_item.get("meta") or {})
    meta["suff0_cos_threshold"] = float(cos_threshold)
    meta["suff0_relaxed_backfill"] = bool(relaxed)
    out["meta"] = meta
    return out, relaxed


def build_multihop_suff0_pool(
    intact_item: Mapping[str, Any],
    extra_distractors: Sequence[Mapping[str, Any]],
    target_k: int = 20,
    shuffle_seed: int = 12345,
) -> Dict[str, Any]:
    """Drop one gold hop from a multi-hop pool and backfill one disjoint non-gold distractor."""
    item_id = str(intact_item["item_id"])
    rng = _deterministic_rng(shuffle_seed, f"mh_suff0::{item_id}")
    cands = [dict(c) for c in intact_item["candidates"]]
    gold_positions = [i for i, c in enumerate(cands) if c.get("is_gold")]
    if not gold_positions:
        raise ValueError(f"Expected >= 1 gold passage in intact multi-hop item {item_id}")

    drop_pos = rng.choice(gold_positions)
    dropped_alnum = normalize_alnum_passage_key(str(cands[drop_pos]["formatted"]))
    existing_alnum = {normalize_alnum_passage_key(str(c["formatted"])) for c in cands}
    existing_alnum.add(dropped_alnum)
    gold_titles = {str(c.get("title", "")).strip().lower() for c in cands if c.get("is_gold")}

    replacement: Optional[Dict[str, Any]] = None
    for d in extra_distractors:
        if d.get("is_gold"):
            continue
        ak = normalize_alnum_passage_key(str(d["formatted"]))
        dt = str(d.get("title", "")).strip().lower()
        if ak in existing_alnum or (dt and dt in gold_titles):
            continue
        replacement = dict(d)
        replacement["is_gold"] = False
        replacement["hop_idx"] = None
        break
    if replacement is None:
        raise RuntimeError(f"Failed to locate non-gold backfill distractor for multi-hop item {item_id}")

    cands[drop_pos] = replacement
    cands = cands[:target_k]
    rng.shuffle(cands)

    rem_gold = [i for i, c in enumerate(cands) if c.get("is_gold")]
    out = dict(intact_item)
    out["candidates"] = cands
    out["gold_indices"] = rem_gold
    out["gold_hop_order"] = [
        i for i in sorted(rem_gold, key=lambda idx: int(cands[idx].get("hop_idx") or 0))
    ]
    out["sufficient"] = 0
    out["dropout_mode"] = "drop_1_hop"
    out["is_onehop"] = False
    return out


def load_v21_eval_pools_bundle(
    pools_dir: Path,
    manifest_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load non-sealed Scry 2.1 dev/calibration pools and verify all four holdout locks."""
    eff_manifest = Path(manifest_path) if manifest_path is not None else resolve_split_manifest_path("v21_split_manifest.json")
    pdir = Path(pools_dir)
    bundle: Dict[str, Any] = {
        "nq_dev_d50": json.loads((pdir / "nq_dev_d50.json").read_text(encoding="utf-8")),
        "msmarco_dev_d50": json.loads((pdir / "msmarco_dev_d50.json").read_text(encoding="utf-8")),
        "scifact_dev_d50": json.loads((pdir / "scifact_dev_d50.json").read_text(encoding="utf-8")),
        "trec_dl19_dev_d50": json.loads((pdir / "trec_dl19_dev_d50.json").read_text(encoding="utf-8")),
        "trec_dl19_verified_nonrel_d20": json.loads(
            (pdir / "trec_dl19_verified_nonrel_d20.json").read_text(encoding="utf-8")
        ),
        "v21_cal_tune_intact_d20": json.loads(
            (pdir / "v21_cal_tune_intact_d20.json").read_text(encoding="utf-8")
        ),
        "v21_cal_tune_suff_view_d20": json.loads(
            (pdir / "v21_cal_tune_suff_view_d20.json").read_text(encoding="utf-8")
        ),
        "mixed_1h_4h_dev_intact_d20": json.loads(
            (pdir / "mixed_1h_4h_dev_intact_d20.json").read_text(encoding="utf-8")
        ),
        "mixed_1h_4h_dev_suff_view_d20": json.loads(
            (pdir / "mixed_1h_4h_dev_suff_view_d20.json").read_text(encoding="utf-8")
        ),
        "slot_bias_1hop_d20": json.loads((pdir / "slot_bias_1hop_d20.json").read_text(encoding="utf-8")),
        "musique_dev_eval_d20": load_musique_dev_eval_pools(seed=42, target_k=20),
        "musique_dev_eval_d50": load_musique_dev_long_pools(target_k=50, split="eval", seed=42),
        "2wiki_varcard_dev_d20": load_2wiki_varcard_dev_pools(seed=42, target_k=20),
    }
    for name in (
        "nq_dev_d50",
        "msmarco_dev_d50",
        "scifact_dev_d50",
        "trec_dl19_dev_d50",
        "trec_dl19_verified_nonrel_d20",
        "v21_cal_tune_intact_d20",
        "mixed_1h_4h_dev_intact_d20",
        "musique_dev_eval_d20",
        "musique_dev_eval_d50",
        "2wiki_varcard_dev_d20",
    ):
        assert_pool_v21_locks(bundle[name], context=f"v21_load:{name}", manifest_path=eff_manifest)
    assert_pool_v21_locks(
        bundle["v21_cal_tune_suff_view_d20"]["suff0_items"],
        context="v21_load:v21_cal_tune_suff0",
        manifest_path=eff_manifest,
    )
    assert_pool_v21_locks(
        bundle["mixed_1h_4h_dev_suff_view_d20"]["suff0_items"],
        context="v21_load:mixed_1h_4h_dev_suff0",
        manifest_path=eff_manifest,
    )
    return bundle


def get_verified_suff_view_slices(
    intact_items: Sequence[Mapping[str, Any]],
    suff_view: Mapping[str, Any],
    *,
    exclude_msmarco: bool = True,
) -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]]]:
    """Split a 50/50 sufficiency view into `(suff1_items, suff0_items)`, optionally excluding sparse MS MARCO."""
    by_id = {str(it["item_id"]): it for it in intact_items}
    suff1 = [by_id[str(iid)] for iid in suff_view["suff1_item_ids"] if str(iid) in by_id]
    suff0 = list(suff_view["suff0_items"])
    if exclude_msmarco:
        suff1 = [it for it in suff1 if str(it.get("dataset", "")).lower() != "msmarco"]
        suff0 = [it for it in suff0 if str(it.get("dataset", "")).lower() != "msmarco"]
    return suff1, suff0


def strip_pred_record(
    item: Mapping[str, Any],
    pred: Mapping[str, Any],
    is_scry: bool,
) -> Dict[str, Any]:
    """Extract compact JSON-serializable prediction fields for one pool item."""
    rec: Dict[str, Any] = {
        "item_id": str(item["item_id"]),
        "scores": [float(x) for x in pred["scores"]],
    }
    if pred.get("probs") is not None:
        rec["probs"] = [float(x) for x in pred["probs"]]
    if is_scry:
        if pred.get("raw_subset_logits_162") is not None:
            rec["raw_subset_logits_162"] = [float(x) for x in pred["raw_subset_logits_162"]]
        if pred.get("top8_indices") is not None:
            rec["top8_indices"] = [int(x) for x in pred["top8_indices"]]
        if pred.get("count_logits") is not None:
            rec["count_logits"] = [float(x) for x in pred["count_logits"]]
        if pred.get("suff_logit") is not None:
            rec["suff_logit"] = float(pred["suff_logit"])
        if pred.get("p_sufficient") is not None:
            rec["p_sufficient"] = float(pred["p_sufficient"])
    if pred.get("latency_ms") is not None:
        rec["latency_ms"] = float(pred["latency_ms"])
    return rec
