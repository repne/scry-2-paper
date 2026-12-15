#!/usr/bin/env python3
"""Download public benchmarks and build Scry 2.1 dev/calibration pools and continuation banks.

Subcommands (run individually or together via `--all`):
  1. `--download-raw` (online): downloads public BEIR (`nq`, `scifact`, `fiqa`, `scidocs`, `nq-train`),
     DPR `nq-test.qa.csv`, MS MARCO (`queries.dev.small.tsv`, `qrels.dev.small.tsv`, `top1000.dev`),
     NIST TREC-DL19/20 top-1000 pools and qrels, Hugging Face dataset snapshots (`hotpot_qa`,
     `2WikiMultihopQA`, `MuSiQue`, `nq_open`), `BAAI/bge-m3`, and streamed `MS MARCO-train` BM25 pools.
     Sealed archives (`fiqa.zip`, `scidocs.zip`, TREC-DL20) are stored under `raw_sealed_archives/`
     without reading sealed passages or relevance labels.
  2. `--build-eval-pools` (offline + GPU `BAAI/bge-m3`): builds non-sealed `d=50` dev pools, `v21_cal_tune`
     fit/val pools (`N=2,408` intact + denoised 50/50 sufficiency view), `Mixed-1h-4h-dev` (`N=2,000`),
     and `slot_bias_1hop_d20` (`N=600`), verifying split-ID parity against `v21_split_manifest.json`
     and enforcing all four holdout locks.
  3. `--build-train-banks` (offline + GPU `BAAI/bge-m3`): builds the 16,000-pool ZPD 1-hop continuation
     bank (`v21_stage1_1hop_bank.json`) and the disjoint multi-hop replay bank
     (`v21_stage1_multihop_bank.json`, excluding 2Wiki so 2Wiki remains out of domain).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import math
import os
import random
import re
import sys
import tarfile
import time
import zipfile
import zlib
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np

from scry.config import get_data_cache_dir, get_v21_data_cache_dir, resolve_split_manifest_path, write_json
from scry.data.bm25 import FastSparseBM25, bm25_tokenize
from scry.data.locks import (
    assert_constant_pool_size,
    assert_zero_gold_paragraph_overlap,
    extract_gold_paragraph_fingerprints,
    load_split_manifest,
    sha256_id_list,
)
from scry.data.open_corpus import format_passage, norm_title, normalize_alnum_passage_key
from scry.data.pools import (
    _build_corpus_and_bm25_from_items,
    _deterministic_rng as _pool_rng,
    _finalize_item,
    _norm_para_key,
    _select_backfill_distractors,
    load_2wiki_dev_500_1500,
    load_2wiki_varcard_dev_pools,
    load_hotpotqa_train_20k,
    load_hotpotqa_val_500,
    load_musique_dev_eval_pools,
    load_musique_dev_long_pools,
    load_musique_dev_tune_pools,
    load_musique_pools,
)
from scry.data.v2_locks import (
    get_2wiki_varcard_dev_ids,
    get_musique_dev_eval_ids,
    get_musique_dev_tune_ids,
    get_sealed_v2_2wiki_varcard_ids,
)
from scry.data.v2_schedules import apply_frontier_only_bridge_spans, build_rebalanced_prefix_schedule
from scry.data.v21_locks import (
    _verify_v21_manifest_dict,
    assert_disjoint_splits_and_questions,
    assert_pool_v21_locks,
    get_v21_lock_hygiene_summary,
    load_v21_split_manifest,
    namespace_v21_id,
    normalize_question_key,
)
from scry.data.v21_pools import (
    build_1hop_pool_item,
    build_denoised_1hop_suff0_pool,
    build_multihop_suff0_pool,
    contains_short_answer_alias,
    load_dpr_nq_short_answers,
    parse_beir_qrels_tsv,
    parse_trec_qrels_txt,
    rerank_bm25_pools_with_bgem3,
    run_nq_global_bm25_top100,
)
from scry.data.v21_unseal import resolve_hf_hub_dir
from scry.eval.v21_calibration import compute_ndcg_cut_k, compute_pool_ceiling_ndcg_cut_k

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
DPR_NQ_TEST_QA_URL = "https://dl.fbaipublicfiles.com/dpr/data/retriever/nq-test.qa.csv"
MSMARCO_TOP1000_DEV_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/top1000.dev.tar.gz"
MSMARCO_QUERIES_TAR_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/queries.tar.gz"
MSMARCO_QRELS_DEV_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/qrels.dev.small.tsv"
MSMARCO_COLLECTION_TAR_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/collection.tar.gz"
TREC_DL19_TOP1000_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-passagetest2019-top1000.tsv.gz"
TREC_DL19_QRELS_URL = "https://trec.nist.gov/data/deep/2019qrels-pass.txt"
TREC_DL20_TOP1000_URL = "https://msmarco.z22.web.core.windows.net/msmarcoranking/msmarco-passagetest2020-top1000.tsv.gz"
TREC_DL20_QRELS_URL = "https://trec.nist.gov/data/deep/2020qrels-pass.txt"
TEVATRON_MSMARCO_TRAIN_URL = "https://huggingface.co/datasets/Tevatron/msmarco-passage/resolve/main/train.jsonl.gz"
SBERT_MSMARCO_BM25_1K_URL = (
    "https://huggingface.co/datasets/sentence-transformers/msmarco-hard-negatives/resolve/main/"
    "msmarco-hard-negatives-bm25_1k.jsonl.gz"
)
SBERT_MSMARCO_HN_URL = (
    "https://huggingface.co/datasets/sentence-transformers/msmarco-hard-negatives/resolve/main/"
    "msmarco-hard-negatives.jsonl.gz"
)

_MOJIBAKE_RE = re.compile(r"Ã[\x80-\xbf]|Â[\x80-\xbf]|â[\x80-\x9f]|[\x80-\x9f]")
_INTERROGATIVE_OPENERS: Set[str] = {
    "who", "what", "where", "when", "why", "how", "which", "whom", "whose",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "should",
    "would", "will", "shall", "has", "have", "had", "may", "might",
}
_NQ_CONTENT_STOPWORDS: Set[str] = {
    "the", "a", "an", "of", "in", "to", "and", "or", "is", "are", "was", "were",
    "be", "been", "being", "for", "on", "at", "by", "with", "from", "as", "that",
    "this", "it", "its",
}


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _natural_id_sort_key(raw_id: str) -> Tuple[int, Any]:
    s = str(raw_id)
    return (0, int(s)) if s.isdigit() else (1, s)


def _write_json_compact(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _download_file(url: str, dest: Path, force: bool = False, timeout_s: int = 300) -> Path:
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        return dest
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    print(f"[download] {url} -> {dest}", flush=True)
    with requests.get(url, stream=True, timeout=(30, timeout_s)) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    os.replace(tmp, dest)
    return dest


def _extract_beir_zip(zip_path: Path, out_dir: Path, dataset_prefix: str) -> None:
    wanted = {
        "corpus.jsonl": out_dir / "corpus.jsonl",
        "queries.jsonl": out_dir / "queries.jsonl",
        "qrels/test.tsv": out_dir / "qrels" / "test.tsv",
    }
    if all(p.is_file() and p.stat().st_size > 0 for p in wanted.values()):
        return
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            norm = member.replace("\\", "/").lstrip("/")
            if ".." in norm.split("/"):
                raise ValueError(f"Unsafe archive member path: {member!r}")
            stripped = norm[len(dataset_prefix) + 1 :] if norm.startswith(f"{dataset_prefix}/") else norm
            if stripped in wanted:
                dst_p = wanted[stripped]
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst_p.with_name(f".{dst_p.name}.tmp.{os.getpid()}")
                with zf.open(member, "r") as src, open(tmp, "wb") as dst:
                    while True:
                        buf = src.read(1 << 20)
                        if not buf:
                            break
                        dst.write(buf)
                os.replace(tmp, dst_p)
    for rel, dst_p in wanted.items():
        if not dst_p.is_file() or dst_p.stat().st_size == 0:
            raise RuntimeError(f"Missing {rel} after extracting {zip_path}")


def has_utf8_mojibake(text: str) -> bool:
    return bool(text) and bool(_MOJIBAKE_RE.search(text))


def repair_double_encoded_utf8(text: str) -> str:
    if not text or not _MOJIBAKE_RE.search(text):
        return text

    def _count(s: str) -> int:
        return len(_MOJIBAKE_RE.findall(s))

    def _fix_run(match: re.Match[str]) -> str:
        chunk = match.group(0)
        try:
            fixed = chunk.encode("latin-1").decode("utf-8")
            return fixed if _count(fixed) < _count(chunk) else chunk
        except (UnicodeEncodeError, UnicodeDecodeError):
            return chunk

    cur = text
    for _ in range(2):
        cur_cnt = _count(cur)
        if cur_cnt == 0:
            break
        try:
            cand = cur.encode("latin-1").decode("utf-8")
            if _count(cand) < cur_cnt:
                cur = cand
                continue
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass
        cand2 = re.sub(r"[\x80-\xff]+", _fix_run, cur)
        if _count(cand2) < cur_cnt:
            cur = cand2
        else:
            break
    return cur


def is_declarative_or_technical_query(question: str) -> bool:
    s = str(question or "").strip()
    if not s:
        return False
    tokens = re.findall(r"[a-z0-9]+", s.lower())
    if not tokens:
        return False
    if tokens[0] in _INTERROGATIVE_OPENERS:
        return False
    if s.endswith("?") and len(tokens) >= 2 and tokens[1] in _INTERROGATIVE_OPENERS:
        return False
    return True


def collect_forbidden_ids_and_questions(
    manifest_path: Path,
    eval_pools_dir: Optional[Path] = None,
) -> Tuple[Set[str], Set[str], Set[str], Set[str], Set[Tuple[str, str]]]:
    """Collect `{tune, dev, sealed}` IDs, normalized questions, and dev multi-hop gold fingerprints."""
    m = load_v21_split_manifest(manifest_path)
    forbidden_ids: Set[str] = set()
    for k, vals in m.items():
        if isinstance(vals, list) and k.endswith("_ids"):
            for x in vals:
                sx = str(x)
                forbidden_ids.add(sx)
                if ":" in sx:
                    forbidden_ids.add(sx.split(":", 1)[1])

    forbidden_qkeys: Set[str] = set()
    forbidden_mh_titles: Set[str] = set()
    forbidden_mh_para_keys: Set[str] = set()
    forbidden_mh_pairs: Set[Tuple[str, str]] = set()

    if eval_pools_dir is not None and eval_pools_dir.is_dir():
        for fname in (
            "v21_cal_tune_intact_d20.json",
            "nq_dev_d50.json",
            "msmarco_dev_d50.json",
            "scifact_dev_d50.json",
            "trec_dl19_dev_d50.json",
            "mixed_1h_4h_dev_intact_d20.json",
        ):
            p = eval_pools_dir / fname
            if not p.is_file():
                continue
            for it in json.loads(p.read_text(encoding="utf-8")):
                iid = str(it.get("item_id", ""))
                if iid:
                    forbidden_ids.add(iid)
                    if ":" in iid:
                        forbidden_ids.add(iid.split(":", 1)[1])
                raw_qid = (it.get("meta") or {}).get("raw_qid")
                if raw_qid is not None:
                    forbidden_ids.add(str(raw_qid))
                qk = normalize_question_key(str(it.get("question", "")))
                if qk:
                    forbidden_qkeys.add(qk)

    dev_mh_sets = [
        load_musique_pools("validation", target_k=20, seed=42),
        load_hotpotqa_val_500(seed=42, target_k=20),
        load_2wiki_varcard_dev_pools(seed=42, target_k=20),
        load_2wiki_dev_500_1500(seed=42, target_k=20),
    ]
    for rows in dev_mh_sets:
        for it in rows:
            iid = str(it.get("item_id", ""))
            if iid:
                forbidden_ids.add(iid)
            qk = normalize_question_key(str(it.get("question", "")))
            if qk:
                forbidden_qkeys.add(qk)
        pair_set, text_set = extract_gold_paragraph_fingerprints(rows)
        forbidden_mh_pairs.update(pair_set)
        forbidden_mh_titles.update(t for t, _ in pair_set if t)
        forbidden_mh_para_keys.update(text_set)

    return forbidden_ids, forbidden_qkeys, forbidden_mh_titles, forbidden_mh_para_keys, forbidden_mh_pairs


def _stream_gzip_jsonl(url: str, timeout: int = 90) -> Iterable[Dict[str, Any]]:
    import requests

    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
        buf = b""
        for chunk in resp.iter_content(chunk_size=1 << 18):
            if not chunk:
                continue
            buf += decomp.decompress(chunk)
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                s = line.decode("utf-8", errors="replace").strip()
                if s:
                    yield json.loads(s)
        tail = decomp.flush()
        if tail:
            buf += tail
        s = buf.decode("utf-8", errors="replace").strip()
        if s:
            yield json.loads(s)


def _prefetch_msmarco_train_top100(
    out_jsonl_gz: Path,
    forbidden_ids: Set[str],
    forbidden_qkeys: Set[str],
    target_queries: int = 28000,
    min_cands_per_query: int = 100,
    force: bool = False,
) -> Dict[str, Any]:
    if out_jsonl_gz.is_file() and out_jsonl_gz.stat().st_size > 0 and not force:
        n_cached = sum(1 for line in gzip.open(out_jsonl_gz, "rt", encoding="utf-8") if line.strip())
        if n_cached >= 14000:
            return {"source": "cached", "n_queries": n_cached, "min_cands": min_cands_per_query}

    import requests

    out_jsonl_gz.parent.mkdir(parents=True, exist_ok=True)
    tevatron_ok = False
    try:
        probe: List[Dict[str, Any]] = []
        for row in _stream_gzip_jsonl(TEVATRON_MSMARCO_TRAIN_URL):
            probe.append(row)
            if len(probe) >= 40:
                break
        med_cnt = float(
            np.median([len(r.get("positive_passages") or []) + len(r.get("negative_passages") or []) for r in probe])
        ) if probe else 0.0
        tevatron_ok = med_cnt >= float(min_cands_per_query)
    except Exception:
        tevatron_ok = False

    decl_target = int(math.ceil(0.42 * target_queries))
    wh_target = target_queries - decl_target

    if tevatron_ok:
        decl_rows: List[Dict[str, Any]] = []
        wh_rows: List[Dict[str, Any]] = []
        seen_qids: Set[str] = set()
        seen_qkeys: Set[str] = set()
        for row in _stream_gzip_jsonl(TEVATRON_MSMARCO_TRAIN_URL):
            qid = str(row.get("query_id", "")).strip()
            query = repair_double_encoded_utf8(str(row.get("query", "")).strip())
            if not qid or not query:
                continue
            ns_qid = namespace_v21_id("msmarco", qid)
            qk = normalize_question_key(query)
            if qid in forbidden_ids or ns_qid in forbidden_ids or qk in forbidden_qkeys or qid in seen_qids or qk in seen_qkeys:
                continue
            pos_list = row.get("positive_passages") or []
            neg_list = row.get("negative_passages") or []
            if len(pos_list) < 1 or len(pos_list) + len(neg_list) < min_cands_per_query:
                continue
            is_decl = is_declarative_or_technical_query(query)
            if is_decl and len(decl_rows) >= decl_target:
                if len(wh_rows) >= wh_target:
                    break
                continue
            if (not is_decl) and len(wh_rows) >= wh_target:
                if len(decl_rows) >= decl_target:
                    break
                continue
            pos_pids: List[str] = []
            cands: List[Dict[str, Any]] = []
            seen_d: Set[str] = set()
            for p in pos_list:
                did = str(p.get("docid", "")).strip()
                if not did or did in seen_d:
                    continue
                seen_d.add(did)
                pos_pids.append(did)
                cands.append(
                    {
                        "doc_id": did,
                        "title": repair_double_encoded_utf8(str(p.get("title", "") or "")),
                        "text": repair_double_encoded_utf8(str(p.get("text", "") or "")),
                        "is_pos": True,
                    }
                )
            for n_p in neg_list:
                if len(cands) >= 120:
                    break
                did = str(n_p.get("docid", "")).strip()
                if not did or did in seen_d:
                    continue
                seen_d.add(did)
                cands.append(
                    {
                        "doc_id": did,
                        "title": repair_double_encoded_utf8(str(n_p.get("title", "") or "")),
                        "text": repair_double_encoded_utf8(str(n_p.get("text", "") or "")),
                        "is_pos": False,
                    }
                )
            if len(cands) < min_cands_per_query or not pos_pids:
                continue
            for r_i, c in enumerate(cands, start=1):
                c["bm25_rank"] = r_i
            rec = {"qid": qid, "query": query, "pos_pids": pos_pids, "candidates_bm25_100": cands}
            seen_qids.add(qid)
            seen_qkeys.add(qk)
            if is_decl:
                decl_rows.append(rec)
            else:
                wh_rows.append(rec)
            if len(decl_rows) >= decl_target and len(wh_rows) >= wh_target:
                break
        all_rows = decl_rows + wh_rows
        tmp = out_jsonl_gz.with_name(f".{out_jsonl_gz.name}.tmp.{os.getpid()}")
        with gzip.open(tmp, "wt", encoding="utf-8") as gz:
            for r in all_rows:
                gz.write(json.dumps(r, separators=(",", ":")) + "\n")
        os.replace(tmp, out_jsonl_gz)
        return {
            "source": TEVATRON_MSMARCO_TRAIN_URL,
            "n_queries": len(all_rows),
            "min_cands": min((len(r["candidates_bm25_100"]) for r in all_rows), default=0),
        }

    queries_map: Dict[str, str] = {}
    with requests.get(MSMARCO_QUERIES_TAR_URL, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
            for member in tf:
                if member.name.endswith("queries.train.tsv"):
                    f = tf.extractfile(member)
                    if f is not None:
                        for raw_l in f:
                            parts = raw_l.decode("utf-8", errors="replace").rstrip("\n").split("\t")
                            if len(parts) >= 2:
                                queries_map[parts[0].strip()] = repair_double_encoded_utf8(parts[1].strip())
                    break

    selected_specs: List[Tuple[str, str, List[str], List[str]]] = []
    n_decl, n_wh = 0, 0
    seen_qids_f: Set[str] = set()
    seen_qkeys_f: Set[str] = set()
    needed_pids: Set[str] = set()
    src_used = SBERT_MSMARCO_BM25_1K_URL
    for try_url in (SBERT_MSMARCO_BM25_1K_URL, SBERT_MSMARCO_HN_URL):
        try:
            for row in _stream_gzip_jsonl(try_url):
                qid = str(row.get("qid", "")).strip()
                query = queries_map.get(qid, "")
                if not qid or not query:
                    continue
                ns_qid = namespace_v21_id("msmarco", qid)
                qk = normalize_question_key(query)
                if qid in forbidden_ids or ns_qid in forbidden_ids or qk in forbidden_qkeys or qid in seen_qids_f or qk in seen_qkeys_f:
                    continue
                pos_ids = [str(x) for x in (row.get("pos") or [])]
                bm25_negs = [str(x) for x in ((row.get("neg") or {}).get("bm25") or [])]
                if len(pos_ids) < 1 or len(pos_ids) + len(bm25_negs) < min_cands_per_query:
                    continue
                is_decl = is_declarative_or_technical_query(query)
                if is_decl and n_decl >= decl_target:
                    if n_wh >= wh_target:
                        break
                    continue
                if (not is_decl) and n_wh >= wh_target:
                    if n_decl >= decl_target:
                        break
                    continue
                top_negs = [p for p in bm25_negs if p not in set(pos_ids)][:110]
                if len(pos_ids) + len(top_negs) < min_cands_per_query:
                    continue
                selected_specs.append((qid, query, pos_ids, top_negs))
                seen_qids_f.add(qid)
                seen_qkeys_f.add(qk)
                needed_pids.update(pos_ids)
                needed_pids.update(top_negs)
                if is_decl:
                    n_decl += 1
                else:
                    n_wh += 1
                if n_decl >= decl_target and n_wh >= wh_target:
                    break
            src_used = try_url
            if len(selected_specs) >= int(0.8 * target_queries):
                break
        except Exception:
            continue

    pid_to_text: Dict[str, str] = {}
    with requests.get(MSMARCO_COLLECTION_TAR_URL, stream=True, timeout=300) as resp:
        resp.raise_for_status()
        with tarfile.open(fileobj=resp.raw, mode="r|gz") as tf:
            for member in tf:
                if member.name.endswith("collection.tsv"):
                    f = tf.extractfile(member)
                    if f is not None:
                        for raw_l in f:
                            tab = raw_l.find(b"\t")
                            if tab < 0:
                                continue
                            pid = raw_l[:tab].decode("utf-8", errors="replace").strip()
                            if pid in needed_pids:
                                pid_to_text[pid] = repair_double_encoded_utf8(
                                    raw_l[tab + 1 :].decode("utf-8", errors="replace").strip()
                                )
                                if len(pid_to_text) == len(needed_pids):
                                    break
                    break

    all_rows_f: List[Dict[str, Any]] = []
    for qid, query, pos_ids, top_negs in selected_specs:
        cands_f = []
        valid_pos = []
        for pid in pos_ids:
            if pid in pid_to_text:
                valid_pos.append(pid)
                cands_f.append({"doc_id": pid, "title": "", "text": pid_to_text[pid], "is_pos": True})
        for pid in top_negs:
            if pid in pid_to_text:
                cands_f.append({"doc_id": pid, "title": "", "text": pid_to_text[pid], "is_pos": False})
        if not valid_pos or len(cands_f) < min_cands_per_query:
            continue
        for r_i, c in enumerate(cands_f, start=1):
            c["bm25_rank"] = r_i
        all_rows_f.append({"qid": qid, "query": query, "pos_pids": valid_pos, "candidates_bm25_100": cands_f})

    tmp = out_jsonl_gz.with_name(f".{out_jsonl_gz.name}.tmp.{os.getpid()}")
    with gzip.open(tmp, "wt", encoding="utf-8") as gz:
        for r in all_rows_f:
            gz.write(json.dumps(r, separators=(",", ":")) + "\n")
    os.replace(tmp, out_jsonl_gz)
    return {
        "source": src_used,
        "n_queries": len(all_rows_f),
        "min_cands": min((len(r["candidates_bm25_100"]) for r in all_rows_f), default=0),
    }


def download_all_v21_raw(
    data_v21_dir: Path,
    manifest_path: Path,
    eval_pools_dir: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Download public benchmark archives and pre-cache HF dataset/model snapshots."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

    os.environ["HF_HUB_OFFLINE"] = "0"
    os.environ["TRANSFORMERS_OFFLINE"] = "0"

    nq_dir = data_v21_dir / "nq"
    nq_zip = _download_file(f"{BEIR_BASE_URL}/nq.zip", nq_dir / "nq.zip", force=force)
    _extract_beir_zip(nq_zip, nq_dir, "nq")
    _download_file(DPR_NQ_TEST_QA_URL, nq_dir / "nq-test.qa.csv", force=force)

    sf_dir = data_v21_dir / "scifact"
    sf_zip = _download_file(f"{BEIR_BASE_URL}/scifact.zip", sf_dir / "scifact.zip", force=force)
    _extract_beir_zip(sf_zip, sf_dir, "scifact")

    marco_dir = data_v21_dir / "msmarco_dev"
    marco_dir.mkdir(parents=True, exist_ok=True)
    _download_file(MSMARCO_QRELS_DEV_URL, marco_dir / "qrels.dev.small.tsv", force=force)
    if force or not (marco_dir / "queries.dev.small.tsv").is_file():
        q_tar = _download_file(MSMARCO_QUERIES_TAR_URL, marco_dir / "queries.tar.gz", force=force)
        with tarfile.open(q_tar, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith("queries.dev.small.tsv"):
                    f = tf.extractfile(member)
                    if f is not None:
                        (marco_dir / "queries.dev.small.tsv").write_bytes(f.read())
                    break
    if force or not (marco_dir / "top1000.dev").is_file():
        t_tar = _download_file(MSMARCO_TOP1000_DEV_URL, marco_dir / "top1000.dev.tar.gz", force=force)
        with tarfile.open(t_tar, "r:gz") as tf:
            for member in tf.getmembers():
                if member.name.endswith("top1000.dev"):
                    f = tf.extractfile(member)
                    if f is not None:
                        tmp = marco_dir / f".top1000.dev.tmp.{os.getpid()}"
                        with open(tmp, "wb") as out_f:
                            while True:
                                buf = f.read(1 << 20)
                                if not buf:
                                    break
                                out_f.write(buf)
                        os.replace(tmp, marco_dir / "top1000.dev")
                    break

    dl19_dir = data_v21_dir / "trec_dl19"
    _download_file(TREC_DL19_TOP1000_URL, dl19_dir / "msmarco-passagetest2019-top1000.tsv.gz", force=force)
    _download_file(TREC_DL19_QRELS_URL, dl19_dir / "2019qrels-pass.txt", force=force)

    raw_sealed_dir = data_v21_dir / "raw_sealed_archives"
    _download_file(f"{BEIR_BASE_URL}/fiqa.zip", raw_sealed_dir / "fiqa.zip", force=force)
    _download_file(f"{BEIR_BASE_URL}/scidocs.zip", raw_sealed_dir / "scidocs.zip", force=force)
    _download_file(TREC_DL20_TOP1000_URL, raw_sealed_dir / "msmarco-passagetest2020-top1000.tsv.gz", force=force)
    _download_file(TREC_DL20_QRELS_URL, raw_sealed_dir / "2020qrels-pass.txt", force=force)

    snapshot_download("hotpotqa/hotpot_qa", repo_type="dataset", allow_patterns=["distractor/*.parquet"])
    snapshot_download("framolfese/2WikiMultihopQA", repo_type="dataset", allow_patterns=["data/*.parquet"])
    snapshot_download("BAAI/bge-m3")

    # Warm the shared multi-hop dev/train caches used by Scry 2 and Scry 2.1.
    load_musique_pools("train", target_k=20, seed=42)
    load_musique_pools("validation", target_k=20, seed=42)
    load_hotpotqa_train_20k(seed=42, n_items=20000, target_k=20)
    load_hotpotqa_val_500(seed=42, target_k=20)
    load_2wiki_varcard_dev_pools(seed=42, target_k=20)
    load_2wiki_dev_500_1500(seed=42, target_k=20)

    train_raw_dir = data_v21_dir / "train_raw"
    forbidden_ids, forbidden_qkeys, _, _, _ = collect_forbidden_ids_and_questions(
        manifest_path=manifest_path, eval_pools_dir=eval_pools_dir
    )
    marco_meta = _prefetch_msmarco_train_top100(
        out_jsonl_gz=train_raw_dir / "msmarco_train_top100.jsonl.gz",
        forbidden_ids=forbidden_ids,
        forbidden_qkeys=forbidden_qkeys,
        target_queries=28000,
        min_cands_per_query=100,
        force=force,
    )

    nq_train_dir = train_raw_dir / "nq_train"
    nq_train_zip = _download_file(f"{BEIR_BASE_URL}/nq-train.zip", nq_train_dir / "nq-train.zip", force=force)
    nq_train_out = train_raw_dir / "nq_train_queries_qrels.json"
    if force or not nq_train_out.is_file():
        queries_map: Dict[str, str] = {}
        with zipfile.ZipFile(nq_train_zip, "r") as zf:
            q_m = next(m for m in zf.namelist() if m.replace("\\", "/").endswith("queries.jsonl"))
            qr_m = next(m for m in zf.namelist() if m.replace("\\", "/").endswith("qrels/train.tsv"))
            with zf.open(q_m, "r") as f:
                for raw_b in f:
                    s = raw_b.decode("utf-8", errors="replace").strip()
                    if s:
                        obj = json.loads(s)
                        queries_map[str(obj["_id"]).strip()] = str(obj["text"]).strip()
            qrels_tmp = nq_train_dir / "train_qrels.tsv"
            qrels_tmp.write_bytes(zf.read(qr_m))
            qrels_map = parse_beir_qrels_tsv(qrels_tmp)

        ans_by_qkey: Dict[str, List[str]] = {}
        try:
            files = list_repo_files("google-research-datasets/nq_open", repo_type="dataset")
            for fn in [f for f in files if "train" in f and f.endswith(".parquet")]:
                lp = hf_hub_download("google-research-datasets/nq_open", filename=fn, repo_type="dataset")
                tbl = pq.read_table(lp, columns=["question", "answer"])
                for q_s, a_l in zip(tbl["question"].to_pylist(), tbl["answer"].to_pylist()):
                    qk = normalize_question_key(str(q_s))
                    if qk and a_l:
                        ans_by_qkey[qk] = [str(a) for a in a_l if str(a).strip()]
        except Exception:
            pass

        eligible: List[Dict[str, Any]] = []
        seen_qk: Set[str] = set()
        for qid, qtext in sorted(queries_map.items(), key=lambda kv: _sha256_str(f"nq_train_pick::{kv[0]}")):
            ns_qid = namespace_v21_id("nq", qid)
            qk = normalize_question_key(qtext)
            if not qk or qid in forbidden_ids or ns_qid in forbidden_ids or qk in forbidden_qkeys or qk in seen_qk:
                continue
            qrs = {d: int(r) for d, r in qrels_map.get(qid, {}).items() if int(r) > 0}
            if not qrs:
                continue
            seen_qk.add(qk)
            eligible.append({"qid": qid, "query": qtext, "full_qrels": qrs, "aliases": ans_by_qkey.get(qk, [])})
            if len(eligible) >= 12000:
                break
        _write_json_compact(nq_train_out, eligible)

    return {"data_v21_dir": str(data_v21_dir), "msmarco_train": marco_meta}


def _extract_sealed_ids_only(
    data_v21_dir: Path,
    hf_hub_dir: Path,
) -> Dict[str, List[str]]:
    """Extract query IDs for `v21_sealed_eval` without reading sealed passages or positive qrel docs."""
    import pyarrow.parquet as pq

    raw_sealed_dir = data_v21_dir / "raw_sealed_archives"

    fiqa_raw: Set[str] = set()
    with zipfile.ZipFile(raw_sealed_dir / "fiqa.zip", "r") as zf:
        qm = next(m for m in zf.namelist() if m.replace("\\", "/").endswith("qrels/test.tsv"))
        with zf.open(qm, "r") as f:
            for line_no, raw_b in enumerate(f, start=1):
                line = raw_b.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                parts = line.split("\t") if "\t" in line else line.split()
                if line_no == 1 and parts[0].lower() in ("query-id", "query_id", "qid"):
                    continue
                fiqa_raw.add(str(parts[0]).strip())
    fiqa_sorted = sorted(fiqa_raw, key=_natural_id_sort_key)
    fiqa_sealed_ids = [namespace_v21_id("fiqa", q) for q in fiqa_sorted]
    mixed_fiqa_sealed_ids = [
        namespace_v21_id("fiqa", q)
        for q in sorted(fiqa_sorted, key=lambda q: _sha256_str(f"v21_mixed_fiqa:{q}"))[:400]
    ]

    scidocs_raw: List[str] = []
    with zipfile.ZipFile(raw_sealed_dir / "scidocs.zip", "r") as zf:
        qm = next(m for m in zf.namelist() if m.replace("\\", "/").endswith("queries.jsonl"))
        with zf.open(qm, "r") as f:
            for raw_b in f:
                s = raw_b.decode("utf-8", errors="replace").strip()
                if s:
                    scidocs_raw.append(str(json.loads(s)["_id"]).strip())
    scidocs_sealed_ids = [namespace_v21_id("scidocs", q) for q in sorted(set(scidocs_raw), key=_natural_id_sort_key)]

    dl20_pos: Set[str] = set()
    with open(raw_sealed_dir / "2020qrels-pass.txt", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4 and int(parts[3]) > 0:
                dl20_pos.add(str(parts[0]).strip())
    trec_dl20_sealed_ids = [namespace_v21_id("trec_dl20", q) for q in sorted(dl20_pos, key=_natural_id_sort_key)]

    hp_pqs = sorted((hf_hub_dir / "datasets--hotpotqa--hotpot_qa" / "snapshots").glob("*/distractor/validation-*.parquet"))
    if not hp_pqs:
        raise FileNotFoundError(f"HotpotQA validation parquet not cached under {hf_hub_dir}")
    hp_ids = [str(x) for x in pq.read_table(hp_pqs[-1], columns=["id"])["id"].to_pylist()]
    hotpotqa_sealed_ids = hp_ids[2000:2500]

    w2_pqs = sorted((hf_hub_dir / "datasets--framolfese--2WikiMultihopQA" / "snapshots").glob("*/data/validation-*.parquet"))
    if not w2_pqs:
        raise FileNotFoundError(f"2Wiki validation parquet not cached under {hf_hub_dir}")
    w2_tbl = pq.read_table(w2_pqs[-1], columns=["id", "type"])
    v1_m = load_split_manifest()
    used = (
        set(v1_m["dev_1500_ids"])
        | set(v1_m["confirm_half1_ids"])
        | set(v1_m["reserve_half2_ids"])
        | set(get_2wiki_varcard_dev_ids())
        | set(get_sealed_v2_2wiki_varcard_ids())
    )
    comp, bcomp = [], []
    for iid, qt in zip(w2_tbl["id"].to_pylist(), w2_tbl["type"].to_pylist()):
        s_id = str(iid)
        if s_id in used:
            continue
        if str(qt) == "comparison":
            comp.append(s_id)
        elif str(qt) == "bridge_comparison":
            bcomp.append(s_id)
    twowiki_sealed_ids = (
        sorted(set(comp), key=lambda i: _sha256_str(f"v21_2wiki_sealed:{i}"))[:250]
        + sorted(set(bcomp), key=lambda i: _sha256_str(f"v21_2wiki_sealed:{i}"))[:250]
    )

    return {
        "fiqa_sealed_ids": fiqa_sealed_ids,
        "mixed_fiqa_sealed_ids": mixed_fiqa_sealed_ids,
        "scidocs_sealed_ids": scidocs_sealed_ids,
        "trec_dl20_sealed_ids": trec_dl20_sealed_ids,
        "hotpotqa_sealed_ids": hotpotqa_sealed_ids,
        "2wiki_sealed_ids": twowiki_sealed_ids,
    }


def build_v21_eval_pools(
    data_v21_dir: Path,
    eval_pools_dir: Path,
    manifest_path: Path,
    hf_hub_dir: Optional[Path] = None,
    device: str = "cuda:0",
    n_workers: int = 16,
    bge_batch_size: int = 256,
    write_split_manifest: bool = False,
) -> Dict[str, Any]:
    """Build non-sealed Scry 2.1 dev and calibration pools offline and verify four-holdout locks."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    nq_dir = data_v21_dir / "nq"
    sf_dir = data_v21_dir / "scifact"
    marco_dir = data_v21_dir / "msmarco_dev"
    dl19_dir = data_v21_dir / "trec_dl19"
    eff_hf_hub = resolve_hf_hub_dir(hf_hub_dir)

    nq_all_qids = [
        str(json.loads(line)["_id"]).strip()
        for line in (nq_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    nq_hash_sorted = sorted(nq_all_qids, key=lambda q: _sha256_str(f"v21_nq:{q}"))
    nq_sealed_raw = nq_hash_sorted[:1000]
    nq_sealed_set = set(nq_sealed_raw)
    nq_dev_raw = nq_hash_sorted[1000:2000]
    nq_tune_cand_raw = nq_hash_sorted[2000:]
    nq_sealed_ids = [namespace_v21_id("nq", q) for q in nq_sealed_raw]
    mixed_nq_sealed_ids = nq_sealed_ids[:550]

    marco_all_qids = [
        line.split("\t")[0].strip()
        for line in (marco_dir / "queries.dev.small.tsv").read_text(encoding="utf-8").splitlines()
        if "\t" in line
    ]
    marco_hash_sorted = sorted(marco_all_qids, key=lambda q: _sha256_str(f"v21_msmarco:{q}"))
    marco_sealed_raw = marco_hash_sorted[:1000]
    marco_sealed_set = set(marco_sealed_raw)
    marco_dev_raw = marco_hash_sorted[1000:2000]
    marco_tune_cand_raw = marco_hash_sorted[2000:]
    msmarco_sealed_ids = [namespace_v21_id("msmarco", q) for q in marco_sealed_raw]
    mixed_msmarco_sealed_ids = msmarco_sealed_ids[:550]

    ext_sealed = _extract_sealed_ids_only(data_v21_dir, eff_hf_hub)
    mixed_1h_4h_sealed_ids = (
        list(mixed_nq_sealed_ids)
        + list(mixed_msmarco_sealed_ids)
        + list(ext_sealed["mixed_fiqa_sealed_ids"])
        + list(ext_sealed["hotpotqa_sealed_ids"])
        + list(ext_sealed["2wiki_sealed_ids"])
    )

    # Non-sealed NQ global 2-pass BM25 (run CPU worker pool before initializing CUDA).
    nq_qtext: Dict[str, str] = {}
    with open(nq_dir / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rq = str(row["_id"]).strip()
            if rq not in nq_sealed_set:
                nq_qtext[rq] = str(row["text"]).strip()
    nq_qrels_all = parse_beir_qrels_tsv(nq_dir / "qrels" / "test.tsv")
    nq_qrels = {rq: rels for rq, rels in nq_qrels_all.items() if rq not in nq_sealed_set}
    nq_dev_norm_qs = {normalize_question_key(nq_qtext[rq]) for rq in nq_dev_raw}
    nq_tune_clean = [
        rq
        for rq in nq_tune_cand_raw
        if normalize_question_key(nq_qtext[rq]) not in nq_dev_norm_qs
        and any(r > 0 for r in nq_qrels.get(rq, {}).values())
    ]
    nq_query_pairs = [(rq, nq_qtext[rq]) for rq in (nq_dev_raw + nq_tune_clean)]
    _, _, nq_bm25_top100 = run_nq_global_bm25_top100(
        nq_dir / "corpus.jsonl", nq_query_pairs, top_k=100, n_workers=n_workers
    )

    # SciFact full-corpus BM25 top-100.
    sf_corpus_map: Dict[str, Tuple[str, str, str]] = {}
    with open(sf_dir / "corpus.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            did = str(row["_id"]).strip()
            title_s = str(row.get("title", "")).strip()
            body_s = str(row.get("text", "")).strip()
            sf_corpus_map[did] = (title_s, body_s, format_passage(title_s, body_s))
    sf_doc_ids = sorted(sf_corpus_map.keys(), key=_natural_id_sort_key)
    sf_bm25 = FastSparseBM25([sf_corpus_map[d][2] for d in sf_doc_ids], verbose=False)
    sf_qtext_all: Dict[str, str] = {
        str(json.loads(line)["_id"]).strip(): str(json.loads(line)["text"]).strip()
        for line in (sf_dir / "queries.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    sf_qrels = parse_beir_qrels_tsv(sf_dir / "qrels" / "test.tsv")
    sf_raw_qids = sorted(
        (qid for qid, rels in sf_qrels.items() if qid in sf_qtext_all and any(r > 0 for r in rels.values())),
        key=_natural_id_sort_key,
    )
    sf_qtext = {rq: sf_qtext_all[rq] for rq in sf_raw_qids}
    sf_bm25_top100: Dict[str, List[Dict[str, Any]]] = {}
    for rq in sf_raw_qids:
        counts = Counter(bm25_tokenize(sf_qtext[rq]))
        scores = sf_bm25.score_all_weighted([(t, float(c)) for t, c in counts.items()])
        order = sorted(range(len(sf_doc_ids)), key=lambda i: (float(scores[i]), sf_doc_ids[i]), reverse=True)[:100]
        sf_bm25_top100[rq] = [
            {
                "doc_id": sf_doc_ids[i],
                "bm25_rank": rank_i + 1,
                "bm25_score": float(scores[i]),
                "title": "",
                "text": sf_corpus_map[sf_doc_ids[i]][2],
                "formatted": sf_corpus_map[sf_doc_ids[i]][2],
            }
            for rank_i, i in enumerate(order)
        ]
    del sf_bm25

    import torch
    from scry.eval.baselines import BGEM3PoolPredictor

    bge_enc = BGEM3PoolPredictor(
        model_id="BAAI/bge-m3",
        device=device,
        dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
        max_length=512,
        local_files_only=True,
    )
    try:
        nq_reranked, nq_doc_embs = rerank_bm25_pools_with_bgem3(
            bge_enc, nq_qtext, nq_bm25_top100, [rq for rq, _ in nq_query_pairs], batch_size=bge_batch_size
        )
        dpr_ans_map = load_dpr_nq_short_answers(nq_dir / "nq-test.qa.csv")

        nq_dev_d50: List[Dict[str, Any]] = []
        nq_dev_d20_gold: List[Dict[str, Any]] = []
        for rq in nq_dev_raw:
            q_str = nq_qtext[rq]
            aliases = dpr_ans_map.get(normalize_question_key(q_str))
            qrs = nq_qrels.get(rq, {})
            nq_dev_d50.append(build_1hop_pool_item("nq", rq, q_str, nq_reranked[rq], qrs, depth=50, dpr_aliases=aliases))
            if any(int(qrs.get(str(c["doc_id"]), 0)) > 0 for c in nq_reranked[rq][:20]) and len(nq_dev_d20_gold) < 500:
                nq_dev_d20_gold.append(
                    build_1hop_pool_item("nq", rq, q_str, nq_reranked[rq], qrs, depth=20, shuffle_seed=42, dpr_aliases=aliases)
                )
        nq_tune_d20: List[Dict[str, Any]] = []
        seen_nq_q: Set[str] = set()
        for rq in nq_tune_clean:
            q_str = nq_qtext[rq]
            nk_q = normalize_question_key(q_str)
            if nk_q in seen_nq_q:
                continue
            qrs = nq_qrels.get(rq, {})
            if any(int(qrs.get(str(c["doc_id"]), 0)) > 0 for c in nq_reranked[rq][:20]):
                nq_tune_d20.append(
                    build_1hop_pool_item(
                        "nq", rq, q_str, nq_reranked[rq], qrs, depth=20, shuffle_seed=42, dpr_aliases=dpr_ans_map.get(nk_q)
                    )
                )
                seen_nq_q.add(nk_q)
                if len(nq_tune_d20) == 600:
                    break

        # Non-sealed MS MARCO dev.small union-corpus BM25 -> BGE-M3.
        marco_qtext: Dict[str, str] = {}
        with open(marco_dir / "queries.dev.small.tsv", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2 and parts[0].strip() not in marco_sealed_set:
                    marco_qtext[parts[0].strip()] = parts[1].strip()
        marco_qrels: Dict[str, Dict[str, int]] = {}
        with open(marco_dir / "qrels.dev.small.tsv", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 4 and parts[0].strip() not in marco_sealed_set:
                    marco_qrels.setdefault(parts[0].strip(), {})[parts[2].strip()] = int(parts[3])
        marco_dev_norm_qs = {normalize_question_key(marco_qtext[rq]) for rq in marco_dev_raw}
        marco_tune_clean = [
            rq
            for rq in marco_tune_cand_raw
            if normalize_question_key(marco_qtext[rq]) not in marco_dev_norm_qs
            and any(r > 0 for r in marco_qrels.get(rq, {}).values())
        ]
        marco_keep = set(marco_dev_raw) | set(marco_tune_clean[:1400])
        m_pid_to_idx: Dict[str, int] = {}
        m_pids: List[str] = []
        m_passages: List[str] = []
        m_cands: Dict[str, List[int]] = {rq: [] for rq in marco_keep}
        m_seen: Dict[str, Set[str]] = {rq: set() for rq in marco_keep}
        with open(marco_dir / "top1000.dev", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 4:
                    continue
                rq, pid, _q, passage = parts[0].strip(), parts[1].strip(), parts[2], parts[3]
                if rq in marco_sealed_set or rq not in marco_qtext:
                    continue
                p_idx = m_pid_to_idx.get(pid)
                if p_idx is None:
                    p_idx = len(m_passages)
                    m_pid_to_idx[pid] = p_idx
                    m_pids.append(pid)
                    m_passages.append(format_passage("", passage))
                if rq in marco_keep and pid not in m_seen[rq]:
                    m_seen[rq].add(pid)
                    m_cands[rq].append(p_idx)
        m_bm25 = FastSparseBM25(m_passages, verbose=False)
        marco_qids_score = list(marco_dev_raw) + [rq for rq in marco_tune_clean[:1400] if m_cands[rq]]
        marco_bm25_top100: Dict[str, List[Dict[str, Any]]] = {}
        for rq in marco_qids_score:
            counts = Counter(bm25_tokenize(marco_qtext[rq]))
            all_sc = m_bm25.score_all_weighted([(t, float(c)) for t, c in counts.items()])
            ordered = sorted(m_cands[rq], key=lambda idx: (float(all_sc[idx]), m_pids[idx]), reverse=True)[:100]
            marco_bm25_top100[rq] = [
                {
                    "doc_id": m_pids[idx],
                    "bm25_rank": rank_i + 1,
                    "bm25_score": float(all_sc[idx]),
                    "title": "",
                    "text": m_passages[idx],
                    "formatted": m_passages[idx],
                }
                for rank_i, idx in enumerate(ordered)
            ]
        del m_bm25

        marco_reranked, marco_doc_embs = rerank_bm25_pools_with_bgem3(
            bge_enc, marco_qtext, marco_bm25_top100, marco_qids_score, batch_size=bge_batch_size
        )
        marco_dev_d50: List[Dict[str, Any]] = []
        marco_dev_d20_gold: List[Dict[str, Any]] = []
        for rq in marco_dev_raw:
            qrs = marco_qrels.get(rq, {})
            marco_dev_d50.append(build_1hop_pool_item("msmarco", rq, marco_qtext[rq], marco_reranked[rq], qrs, depth=50))
            if any(int(qrs.get(str(c["doc_id"]), 0)) > 0 for c in marco_reranked[rq][:20]) and len(marco_dev_d20_gold) < 500:
                marco_dev_d20_gold.append(
                    build_1hop_pool_item("msmarco", rq, marco_qtext[rq], marco_reranked[rq], qrs, depth=20, shuffle_seed=42)
                )
        marco_tune_d20: List[Dict[str, Any]] = []
        seen_m_q: Set[str] = set()
        for rq in marco_tune_clean[:1400]:
            if rq not in marco_reranked:
                continue
            nk_q = normalize_question_key(marco_qtext[rq])
            if nk_q in seen_m_q:
                continue
            qrs = marco_qrels.get(rq, {})
            if any(int(qrs.get(str(c["doc_id"]), 0)) > 0 for c in marco_reranked[rq][:20]):
                marco_tune_d20.append(
                    build_1hop_pool_item("msmarco", rq, marco_qtext[rq], marco_reranked[rq], qrs, depth=20, shuffle_seed=42)
                )
                seen_m_q.add(nk_q)
                if len(marco_tune_d20) == 600:
                    break

        sf_reranked, sf_doc_embs = rerank_bm25_pools_with_bgem3(
            bge_enc, sf_qtext, sf_bm25_top100, sf_raw_qids, batch_size=bge_batch_size
        )
        scifact_dev_d50: List[Dict[str, Any]] = []
        scifact_dev_d20_gold: List[Dict[str, Any]] = []
        for rq in sf_raw_qids:
            scifact_dev_d50.append(build_1hop_pool_item("scifact", rq, sf_qtext[rq], sf_reranked[rq], sf_qrels[rq], depth=50))
            if any(int(sf_qrels[rq].get(str(c["doc_id"]), 0)) > 0 for c in sf_reranked[rq][:20]) and len(scifact_dev_d20_gold) < 200:
                scifact_dev_d20_gold.append(
                    build_1hop_pool_item("scifact", rq, sf_qtext[rq], sf_reranked[rq], sf_qrels[rq], depth=20, shuffle_seed=42)
                )

        # TREC-DL19 union-corpus BM25 + dense-judged non-relevant pools.
        dl19_qrels = parse_trec_qrels_txt(dl19_dir / "2019qrels-pass.txt")
        dl19_pos = {rq for rq, rels in dl19_qrels.items() if any(int(r) > 0 for r in rels.values())}
        d19_pid_to_idx: Dict[str, int] = {}
        d19_pids: List[str] = []
        d19_passages: List[str] = []
        d19_qtext: Dict[str, str] = {}
        d19_cands: Dict[str, List[int]] = {rq: [] for rq in dl19_pos}
        d19_seen: Dict[str, Set[str]] = {rq: set() for rq in dl19_pos}
        with gzip.open(dl19_dir / "msmarco-passagetest2019-top1000.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 4:
                    continue
                rq, pid, q_s, passage = parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3]
                p_idx = d19_pid_to_idx.get(pid)
                if p_idx is None:
                    p_idx = len(d19_passages)
                    d19_pid_to_idx[pid] = p_idx
                    d19_pids.append(pid)
                    d19_passages.append(format_passage("", passage))
                if rq in dl19_pos:
                    d19_qtext.setdefault(rq, q_s)
                    if pid not in d19_seen[rq]:
                        d19_seen[rq].add(pid)
                        d19_cands[rq].append(p_idx)
        dl19_eval_raw = sorted((rq for rq in dl19_pos if d19_cands.get(rq)), key=_natural_id_sort_key)
        d19_bm25 = FastSparseBM25(d19_passages, verbose=False)
        dl19_bm25_top100: Dict[str, List[Dict[str, Any]]] = {}
        dl19_nonrel_cands: Dict[str, List[Dict[str, Any]]] = {}
        for rq in dl19_eval_raw:
            counts = Counter(bm25_tokenize(d19_qtext[rq]))
            all_sc = d19_bm25.score_all_weighted([(t, float(c)) for t, c in counts.items()])
            ordered_all = sorted(d19_cands[rq], key=lambda idx: (float(all_sc[idx]), d19_pids[idx]), reverse=True)
            dl19_bm25_top100[rq] = [
                {
                    "doc_id": d19_pids[idx],
                    "bm25_rank": rank_i + 1,
                    "bm25_score": float(all_sc[idx]),
                    "title": "",
                    "text": d19_passages[idx],
                    "formatted": d19_passages[idx],
                }
                for rank_i, idx in enumerate(ordered_all[:100])
            ]
            qrs = dl19_qrels[rq]
            ver_zero = [
                {
                    "doc_id": d19_pids[idx],
                    "bm25_rank": rank_i + 1,
                    "bm25_score": float(all_sc[idx]),
                    "title": "",
                    "text": d19_passages[idx],
                    "formatted": d19_passages[idx],
                }
                for rank_i, idx in enumerate(ordered_all)
                if d19_pids[idx] in qrs and int(qrs[d19_pids[idx]]) == 0
            ]
            if len(ver_zero) >= 20:
                dl19_nonrel_cands[rq] = ver_zero[:100]
        del d19_bm25

        dl19_reranked, _ = rerank_bm25_pools_with_bgem3(
            bge_enc, d19_qtext, dl19_bm25_top100, dl19_eval_raw, batch_size=bge_batch_size
        )
        dl19_dev_d50 = [
            build_1hop_pool_item("trec_dl19", rq, d19_qtext[rq], dl19_reranked[rq], dl19_qrels[rq], depth=50, rel_thresh_mrr=2)
            for rq in dl19_eval_raw
        ]
        dl19_nonrel_qids = sorted(dl19_nonrel_cands.keys(), key=_natural_id_sort_key)
        dl19_nonrel_reranked, _ = rerank_bm25_pools_with_bgem3(
            bge_enc, d19_qtext, dl19_nonrel_cands, dl19_nonrel_qids, batch_size=bge_batch_size
        )
        dl19_verified_nonrel_d20 = [
            build_1hop_pool_item(
                "trec_dl19",
                rq,
                d19_qtext[rq],
                dl19_nonrel_reranked[rq],
                dl19_qrels[rq],
                depth=20,
                shuffle_seed=12345,
                rel_thresh_mrr=2,
                extra_meta={"verified_dense_nonrel": True},
            )
            for rq in dl19_nonrel_qids
        ]
    finally:
        del bge_enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    msq_tune_d20 = load_musique_dev_tune_pools(seed=42, target_k=20)
    msq_eval_d20 = load_musique_dev_eval_pools(seed=42, target_k=20)
    msq_d50_by_id = {str(it["item_id"]): it for it in load_musique_dev_long_pools(target_k=50, split="all", seed=42)}
    w2_dev_d20 = load_2wiki_varcard_dev_pools(seed=42, target_k=20)
    for lst in (msq_tune_d20, msq_eval_d20, w2_dev_d20):
        for it in lst:
            it["is_onehop"] = False

    nq_tune_ids = [str(it["item_id"]) for it in nq_tune_d20]
    marco_tune_ids = [str(it["item_id"]) for it in marco_tune_d20]
    nq_cal_ord = sorted(nq_tune_ids, key=lambda i: _sha256_str(f"v21_cal_split:{i}"))
    marco_cal_ord = sorted(marco_tune_ids, key=lambda i: _sha256_str(f"v21_cal_split:{i}"))
    msq_by_hop: Dict[int, List[str]] = {2: [], 3: [], 4: []}
    for it in msq_tune_d20:
        msq_by_hop[int(it["n_hops"])].append(str(it["item_id"]))
    msq_fit_targets = {2: 501, 3: 304, 4: 161}
    msq_cal_fit_ids, msq_cal_val_ids = [], []
    for h in (2, 3, 4):
        ord_h = sorted(msq_by_hop[h], key=lambda i: _sha256_str(f"v21_cal_split:{i}"))
        msq_cal_fit_ids.extend(ord_h[: msq_fit_targets[h]])
        msq_cal_val_ids.extend(ord_h[msq_fit_targets[h] :])

    v21_cal_fit_ids = nq_cal_ord[:480] + marco_cal_ord[:480] + msq_cal_fit_ids
    v21_cal_val_ids = nq_cal_ord[480:] + marco_cal_ord[480:] + msq_cal_val_ids
    fit_set = set(v21_cal_fit_ids)

    cal_tune_intact = []
    for it in list(nq_tune_d20) + list(marco_tune_d20) + list(msq_tune_d20):
        it_c = dict(it)
        it_c["cal_split"] = "fit" if str(it["item_id"]) in fit_set else "val"
        cal_tune_intact.append(it_c)

    msq_eval_by_hop: Dict[int, List[Dict[str, Any]]] = {2: [], 3: [], 4: []}
    for it in msq_eval_d20:
        msq_eval_by_hop[int(it["n_hops"])].append(it)
    mixed_msq_items: List[Dict[str, Any]] = []
    for h, tgt in ((2, 259), (3, 157), (4, 84)):
        ord_h = sorted(msq_eval_by_hop[h], key=lambda it: _sha256_str(f"v21_mixed_dev:{it['item_id']}"))
        mixed_msq_items.extend(ord_h[:tgt])

    w2_comp = sorted([it for it in w2_dev_d20 if int(it["n_hops"]) == 2], key=lambda it: _sha256_str(f"v21_mixed_dev:{it['item_id']}"))
    w2_bcomp = sorted([it for it in w2_dev_d20 if int(it["n_hops"]) == 4], key=lambda it: _sha256_str(f"v21_mixed_dev:{it['item_id']}"))
    mixed_w2_items = w2_comp[:150] + w2_bcomp[:150]
    mixed_dev_intact = list(nq_dev_d20_gold) + list(marco_dev_d20_gold) + list(scifact_dev_d20_gold) + mixed_msq_items + mixed_w2_items

    w2_nongold_pool: List[Dict[str, Any]] = []
    seen_w2_ng: Set[str] = set()
    for it in w2_dev_d20:
        for c in it["candidates"]:
            if not c.get("is_gold"):
                ak = normalize_alnum_passage_key(str(c["formatted"]))
                if ak not in seen_w2_ng:
                    seen_w2_ng.add(ak)
                    w2_nongold_pool.append(dict(c))

    def _split_half(items_list: Sequence[Dict[str, Any]], tag: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        ordered = sorted(items_list, key=lambda it: _sha256_str(f"v21_suff_half:{tag}:{it['item_id']}"))
        half = len(ordered) // 2
        return ordered[:half], ordered[half:]

    cal_suff1_ids, cal_suff0_src = [], []
    for ds_name in ("nq", "msmarco", "musique"):
        for csplit in ("fit", "val"):
            sub = [
                it
                for it in cal_tune_intact
                if (it["dataset"] == ds_name or (ds_name == "musique" and "musique" in str(it["dataset"])))
                and it["cal_split"] == csplit
            ]
            s1, s0 = _split_half(sub, f"cal_{ds_name}_{csplit}")
            cal_suff1_ids.extend(str(it["item_id"]) for it in s1)
            cal_suff0_src.extend(s0)
    cal_suff0_items = []
    for it in cal_suff0_src:
        ds = str(it["dataset"])
        if ds == "nq":
            rq = str(it["meta"]["raw_qid"])
            s0_it, _ = build_denoised_1hop_suff0_pool(it, nq_bm25_top100[rq], nq_doc_embs)
        elif ds == "msmarco":
            rq = str(it["meta"]["raw_qid"])
            s0_it, _ = build_denoised_1hop_suff0_pool(it, marco_bm25_top100[rq], marco_doc_embs)
        else:
            s0_it = build_multihop_suff0_pool(it, msq_d50_by_id[str(it["item_id"])]["candidates"])
        s0_it["cal_split"] = it["cal_split"]
        cal_suff0_items.append(s0_it)

    mixed_suff1_ids, mixed_suff0_src = [], []
    for ds_tag, sub in (
        ("nq", nq_dev_d20_gold),
        ("msmarco", marco_dev_d20_gold),
        ("scifact", scifact_dev_d20_gold),
        ("musique", mixed_msq_items),
        ("2wiki", mixed_w2_items),
    ):
        s1, s0 = _split_half(sub, f"mixed_{ds_tag}")
        mixed_suff1_ids.extend(str(it["item_id"]) for it in s1)
        mixed_suff0_src.extend(s0)
    mixed_suff0_items = []
    for it in mixed_suff0_src:
        ds = str(it["dataset"])
        if ds == "nq":
            rq = str(it["meta"]["raw_qid"])
            s0_it, _ = build_denoised_1hop_suff0_pool(it, nq_bm25_top100[rq], nq_doc_embs)
        elif ds == "msmarco":
            rq = str(it["meta"]["raw_qid"])
            s0_it, _ = build_denoised_1hop_suff0_pool(it, marco_bm25_top100[rq], marco_doc_embs)
        elif ds == "scifact":
            rq = str(it["meta"]["raw_qid"])
            s0_it, _ = build_denoised_1hop_suff0_pool(it, sf_bm25_top100[rq], sf_doc_embs)
        elif "2wiki" in ds:
            s0_it = build_multihop_suff0_pool(it, w2_nongold_pool)
        else:
            s0_it = build_multihop_suff0_pool(it, msq_d50_by_id[str(it["item_id"])]["candidates"])
        mixed_suff0_items.append(s0_it)

    slot_bias_native, slot_bias_reversed = [], []
    for it in nq_dev_d20_gold[:200] + marco_dev_d20_gold[:200] + scifact_dev_d20_gold[:200]:
        nat_cands = sorted([dict(c) for c in it["candidates"]], key=lambda c: int(c["bge_m3_rank"]))
        rev_cands = list(reversed([dict(c) for c in nat_cands]))
        it_nat = dict(it)
        it_nat["candidates"] = nat_cands
        it_nat["gold_indices"] = [i for i, c in enumerate(nat_cands) if c["is_gold"]]
        it_nat["gold_hop_order"] = list(it_nat["gold_indices"])
        slot_bias_native.append(it_nat)
        it_rev = dict(it)
        it_rev["candidates"] = rev_cands
        it_rev["gold_indices"] = [i for i, c in enumerate(rev_cands) if c["is_gold"]]
        it_rev["gold_hop_order"] = list(it_rev["gold_indices"])
        slot_bias_reversed.append(it_rev)

    split_lists: Dict[str, List[str]] = {
        "nq_sealed_ids": nq_sealed_ids,
        "msmarco_sealed_ids": msmarco_sealed_ids,
        "fiqa_sealed_ids": ext_sealed["fiqa_sealed_ids"],
        "scidocs_sealed_ids": ext_sealed["scidocs_sealed_ids"],
        "trec_dl20_sealed_ids": ext_sealed["trec_dl20_sealed_ids"],
        "hotpotqa_sealed_ids": ext_sealed["hotpotqa_sealed_ids"],
        "2wiki_sealed_ids": ext_sealed["2wiki_sealed_ids"],
        "mixed_nq_sealed_ids": mixed_nq_sealed_ids,
        "mixed_msmarco_sealed_ids": mixed_msmarco_sealed_ids,
        "mixed_fiqa_sealed_ids": ext_sealed["mixed_fiqa_sealed_ids"],
        "mixed_1h_4h_sealed_ids": mixed_1h_4h_sealed_ids,
        "nq_tune_ids": nq_tune_ids,
        "nq_dev_ids": [str(it["item_id"]) for it in nq_dev_d50],
        "mixed_nq_dev_ids": [str(it["item_id"]) for it in nq_dev_d20_gold],
        "msmarco_tune_ids": marco_tune_ids,
        "msmarco_dev_ids": [str(it["item_id"]) for it in marco_dev_d50],
        "mixed_msmarco_dev_ids": [str(it["item_id"]) for it in marco_dev_d20_gold],
        "scifact_dev_ids": [str(it["item_id"]) for it in scifact_dev_d50],
        "mixed_scifact_dev_ids": [str(it["item_id"]) for it in scifact_dev_d20_gold],
        "trec_dl19_dev_ids": [str(it["item_id"]) for it in dl19_dev_d50],
        "musique_dev_tune_ids": get_musique_dev_tune_ids(),
        "musique_dev_eval_ids": get_musique_dev_eval_ids(),
        "mixed_musique_dev_ids": [str(it["item_id"]) for it in mixed_msq_items],
        "2wiki_varcard_dev_ids": get_2wiki_varcard_dev_ids(),
        "mixed_2wiki_dev_ids": [str(it["item_id"]) for it in mixed_w2_items],
        "v21_cal_fit_ids": v21_cal_fit_ids,
        "v21_cal_val_ids": v21_cal_val_ids,
        "mixed_1h_4h_dev_ids": [str(it["item_id"]) for it in mixed_dev_intact],
    }
    sealed_union = (
        nq_sealed_ids
        + msmarco_sealed_ids
        + ext_sealed["fiqa_sealed_ids"]
        + ext_sealed["scidocs_sealed_ids"]
        + ext_sealed["trec_dl20_sealed_ids"]
        + ext_sealed["hotpotqa_sealed_ids"]
        + ext_sealed["2wiki_sealed_ids"]
    )
    shas = {k: sha256_id_list(v) for k, v in split_lists.items()}
    shas["v21_sealed_eval_ids"] = sha256_id_list(sealed_union)
    manifest_rec: Dict[str, Any] = {
        "schema_version": "scry_v21_split_manifest_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "sealed_touch_policy": "QUERY_IDS_ONLY_ZERO_SEALED_QRELS_OR_PASSAGES_READ",
        "counts": {**{k: len(v) for k, v in split_lists.items()}, "v21_sealed_eval_total": len(sealed_union)},
        "sha256": shas,
        **split_lists,
    }
    _verify_v21_manifest_dict(manifest_rec, source_label="recomputed_v21_split_manifest")
    if manifest_path.is_file() and not write_split_manifest:
        tracked = load_v21_split_manifest(manifest_path)
        for k, sha_v in shas.items():
            if tracked["sha256"].get(k) != sha_v:
                raise RuntimeError(f"Recomputed split SHA mismatch vs {manifest_path} on {k}: {sha_v} != {tracked['sha256'].get(k)}")
    elif write_split_manifest:
        write_json(manifest_path, manifest_rec)

    for pname, plist in (
        ("nq_dev_d50", nq_dev_d50),
        ("msmarco_dev_d50", marco_dev_d50),
        ("scifact_dev_d50", scifact_dev_d50),
        ("trec_dl19_dev_d50", dl19_dev_d50),
        ("trec_dl19_verified_nonrel_d20", dl19_verified_nonrel_d20),
        ("v21_cal_tune_intact_d20", cal_tune_intact),
        ("v21_cal_tune_suff0_d20", cal_suff0_items),
        ("mixed_1h_4h_dev_intact_d20", mixed_dev_intact),
        ("mixed_1h_4h_dev_suff0_d20", mixed_suff0_items),
        ("slot_bias_native", slot_bias_native),
        ("slot_bias_reversed", slot_bias_reversed),
    ):
        assert_pool_v21_locks(plist, context=f"v21_eval_pools:{pname}", manifest_path=manifest_path)

    assert_disjoint_splits_and_questions({"nq_tune": nq_tune_d20, "nq_dev": nq_dev_d50}, context="v21_nq")
    assert_disjoint_splits_and_questions({"marco_tune": marco_tune_d20, "marco_dev": marco_dev_d50}, context="v21_marco")

    eval_pools_dir.mkdir(parents=True, exist_ok=True)
    _write_json_compact(eval_pools_dir / "nq_dev_d50.json", nq_dev_d50)
    _write_json_compact(eval_pools_dir / "msmarco_dev_d50.json", marco_dev_d50)
    _write_json_compact(eval_pools_dir / "scifact_dev_d50.json", scifact_dev_d50)
    _write_json_compact(eval_pools_dir / "trec_dl19_dev_d50.json", dl19_dev_d50)
    _write_json_compact(eval_pools_dir / "trec_dl19_verified_nonrel_d20.json", dl19_verified_nonrel_d20)
    _write_json_compact(eval_pools_dir / "v21_cal_tune_intact_d20.json", cal_tune_intact)
    _write_json_compact(eval_pools_dir / "v21_cal_tune_suff_view_d20.json", {"suff1_item_ids": cal_suff1_ids, "suff0_items": cal_suff0_items})
    _write_json_compact(eval_pools_dir / "mixed_1h_4h_dev_intact_d20.json", mixed_dev_intact)
    _write_json_compact(eval_pools_dir / "mixed_1h_4h_dev_suff_view_d20.json", {"suff1_item_ids": mixed_suff1_ids, "suff0_items": mixed_suff0_items})
    _write_json_compact(eval_pools_dir / "slot_bias_1hop_d20.json", {"native": slot_bias_native, "reversed": slot_bias_reversed})

    def _diag(items: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        nd = [
            compute_ndcg_cut_k([str(c["doc_id"]) for c in it["candidates"]], [float(c["bge_m3_score"]) for c in it["candidates"]], it["full_qrels"], k=10)
            for it in items
        ]
        ceil = [compute_pool_ceiling_ndcg_cut_k([str(c["doc_id"]) for c in it["candidates"]], it["full_qrels"], k=10) for it in items]
        return {
            "n": len(items),
            "bge_m3_ndcg10_pct": round(100.0 * float(np.mean(nd)), 3),
            "pool_ceiling_d50_pct": round(100.0 * float(np.mean(ceil)), 3),
        }

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "eval_pools_dir": str(eval_pools_dir),
        "v21_lock_hygiene": get_v21_lock_hygiene_summary(manifest_path),
        "d50_diagnostics": {
            "nq_dev": _diag(nq_dev_d50),
            "msmarco_dev": _diag(marco_dev_d50),
            "scifact_dev": _diag(scifact_dev_d50),
            "trec_dl19_dev": _diag(dl19_dev_d50),
        },
    }
    write_json(eval_pools_dir / "v21_eval_pools_summary.json", summary)
    return summary


def _nq_norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(s).lower())).strip()


def _nq_content_tokens(s: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in _NQ_CONTENT_STOPWORDS and len(w) > 1}


def _resolve_nq_train_zip_qrel_docs(nq_zip_path: Path, needed_pids: Set[str]) -> Dict[str, Tuple[str, str]]:
    if not needed_pids:
        return {}
    found: Dict[str, Tuple[str, str]] = {}
    with zipfile.ZipFile(nq_zip_path, "r") as zf:
        c_mem = next(m for m in zf.namelist() if m.replace("\\", "/").endswith("corpus.jsonl"))
        with zf.open(c_mem) as f:
            for line in f:
                q1 = line.find(b'"_id"')
                if q1 < 0:
                    continue
                c1 = line.find(b'"', q1 + 5)
                c2 = line.find(b'"', c1 + 1) if c1 >= 0 else -1
                if c1 < 0 or c2 < 0:
                    continue
                pid = line[c1 + 1 : c2].decode("ascii", errors="ignore")
                if pid in needed_pids:
                    obj = json.loads(line)
                    found[pid] = (str(obj.get("title", "") or ""), str(obj.get("text", "") or ""))
                    if len(found) == len(needed_pids):
                        break
    return found


def _align_nq_train_bm25_qrels_to_beir(
    nq_bm25_rows: Sequence[Dict[str, Any]],
    qrel_docs_by_pid: Mapping[str, Tuple[str, str]],
) -> List[Dict[str, Any]]:
    aligned_rows: List[Dict[str, Any]] = []
    for row in nq_bm25_rows:
        orig_qrels = dict(row.get("full_qrels") or {})
        aliases = [str(a) for a in (row.get("aliases") or []) if str(a).strip()]
        gold_entries: List[Tuple[str, str, Set[str], Set[str], List[str]]] = []
        for pid in orig_qrels:
            gdoc = qrel_docs_by_pid.get(str(pid))
            if gdoc is None:
                continue
            gt = _nq_norm_text(gdoc[0])
            if not gt:
                continue
            gx = _nq_norm_text(gdoc[1])
            gtoks = _nq_content_tokens(gdoc[1])
            gtoks_nt = gtoks - _nq_content_tokens(gt)
            nt_aliases = [a for a in aliases if _nq_norm_text(a) and _nq_norm_text(a) not in gt]
            gold_entries.append((gt, gx, gtoks, gtoks_nt, nt_aliases))

        row_nt_aliases = [
            a for a in aliases if _nq_norm_text(a) and all(_nq_norm_text(a) not in gt for gt, *_ in gold_entries)
        ]
        aligned_qrels: Dict[str, int] = {}
        for c in row.get("candidates_bm25_100") or []:
            ct = _nq_norm_text(str(c.get("title", "")))
            if not ct:
                continue
            cx_raw = str(c.get("text", ""))
            cx = _nq_norm_text(cx_raw)
            cand_words = len(cx.split())
            ctoks = _nq_content_tokens(cx_raw)
            best_rel = 0
            for gt, gx, gtoks, gtoks_nt, nt_aliases in gold_entries:
                if ct != gt:
                    continue
                nt_hit = bool(nt_aliases) and contains_short_answer_alias(cx_raw, nt_aliases)
                if cand_words < 8 and not (len(gtoks) < 8 and nt_hit):
                    continue
                sub_ok = (min(len(gx), len(cx)) >= 40) and (gx in cx or cx in gx)
                ctoks_nt = ctoks - _nq_content_tokens(gt)
                min_nt = min(len(gtoks_nt), len(ctoks_nt))
                inter_nt = len(gtoks_nt & ctoks_nt)
                ov_ratio = (inter_nt / float(min_nt)) if min_nt > 0 else 0.0
                ov_50 = min_nt >= 5 and inter_nt >= 4 and ov_ratio >= 0.50
                ov_55 = min_nt >= 5 and inter_nt >= 4 and ov_ratio >= 0.55
                short_al_ok = len(gtoks_nt) < 5 and nt_hit
                rel = 2 if (sub_ok or (ov_50 and nt_hit) or short_al_ok) else (1 if ov_55 else 0)
                if rel > best_rel:
                    best_rel = rel
            if best_rel > 0:
                did = str(c["doc_id"])
                aligned_qrels[did] = max(int(aligned_qrels.get(did, 0)), best_rel)

        out_r = dict(row)
        out_r["non_title_aliases"] = row_nt_aliases
        out_r["full_qrels"] = aligned_qrels
        aligned_rows.append(out_r)
    return aligned_rows


def _clean_and_rerank_msmarco_train_bm25(raw_rows: Sequence[Dict[str, Any]], top_k: int = 100) -> List[Dict[str, Any]]:
    pid_to_idx: Dict[str, int] = {}
    unique_pids: List[str] = []
    unique_titles: List[str] = []
    unique_texts: List[str] = []
    unique_formatted: List[str] = []
    parsed_rows: List[Tuple[str, str, List[str], List[int]]] = []
    n_total, n_after = 0, 0
    for row in raw_rows:
        qid = str(row["qid"]).strip()
        query = repair_double_encoded_utf8(str(row["query"]).strip())
        pos_pids = [str(p) for p in (row.get("pos_pids") or list((row.get("full_qrels") or {}).keys()))]
        seen_d: Set[str] = set()
        cand_indices: List[int] = []
        for c in row.get("candidates_bm25_100") or []:
            did = str(c["doc_id"]).strip()
            if not did or did in seen_d:
                continue
            seen_d.add(did)
            n_total += 1
            ct = repair_double_encoded_utf8(str(c.get("title", "") or ""))
            cx = repair_double_encoded_utf8(str(c.get("text", "") or ""))
            if has_utf8_mojibake(ct) or has_utf8_mojibake(cx):
                n_after += 1
            p_idx = pid_to_idx.get(did)
            if p_idx is None:
                p_idx = len(unique_formatted)
                pid_to_idx[did] = p_idx
                unique_pids.append(did)
                unique_titles.append(ct)
                unique_texts.append(cx)
                unique_formatted.append(format_passage(ct, cx))
            cand_indices.append(p_idx)
        if cand_indices:
            parsed_rows.append((qid, query, pos_pids, cand_indices))
    if n_after / float(max(1, n_total)) >= 0.0005:
        raise RuntimeError(f"Residual UTF-8 mojibake exceeded 0.05%: {n_after}/{n_total}")

    bm25 = FastSparseBM25(unique_formatted, verbose=False)
    cleaned: List[Dict[str, Any]] = []
    for qid, query, pos_pids, cand_indices in parsed_rows:
        counts = Counter(bm25_tokenize(query))
        all_sc = bm25.score_all_weighted([(t, float(c)) for t, c in counts.items()])
        ordered = sorted(cand_indices, key=lambda idx: (float(all_sc[idx]), unique_pids[idx]), reverse=True)[:top_k]
        pos_set = set(pos_pids)
        cands_out = [
            {
                "doc_id": unique_pids[idx],
                "bm25_rank": rank_i,
                "bm25_score": float(all_sc[idx]),
                "title": unique_titles[idx],
                "text": unique_texts[idx],
                "formatted": unique_formatted[idx],
                "is_pos": unique_pids[idx] in pos_set,
            }
            for rank_i, idx in enumerate(ordered, start=1)
        ]
        cleaned.append(
            {
                "qid": qid,
                "query": query,
                "pos_pids": pos_pids,
                "full_qrels": {pid: 1 for pid in pos_pids},
                "candidates_bm25_100": cands_out,
            }
        )
    del bm25
    return cleaned


def _build_zpd_1hop_pos_pool(
    *,
    dataset: str,
    raw_qid: str,
    question: str,
    bm25_top100_cands: Sequence[Mapping[str, Any]],
    full_qrels: Mapping[str, int],
    doc_emb_map: Mapping[str, np.ndarray],
    aliases: Sequence[str] = (),
    target_k: int = 20,
    dup_cos_threshold: float = 0.90,
    title_dropout_prob: float = 0.30,
    trivial_margin_threshold: float = 0.08,
    seed: int = 20261211,
) -> Optional[Dict[str, Any]]:
    item_id = namespace_v21_id(dataset, raw_qid)
    is_nq = str(dataset) == "nq"
    gold_doc_ids = {str(d) for d, rel in full_qrels.items() if int(rel) > 0}
    if not gold_doc_ids or len(bm25_top100_cands) < target_k:
        return None

    ranked = sorted(
        bm25_top100_cands,
        key=lambda c: (-float(c.get("bge_m3_score", 0.0)), int(c.get("bm25_rank", 999999)), str(c["doc_id"])),
    )
    for r_idx, c in enumerate(ranked, start=1):
        c_copy = dict(c)
        c_copy["bge_m3_rank"] = r_idx
        ranked[r_idx - 1] = c_copy

    top20_pos = [c for c in ranked[:20] if str(c["doc_id"]) in gold_doc_ids]
    if not top20_pos:
        return None
    top20_rel2 = [c for c in top20_pos if int(full_qrels.get(str(c["doc_id"]), 0)) >= 2]
    pos_cand = dict(top20_rel2[0] if top20_rel2 else top20_pos[0])
    pos_did = str(pos_cand["doc_id"])
    pos_title_norm = _nq_norm_text(str(pos_cand.get("title", "")))
    pos_bge_rank = int(pos_cand["bge_m3_rank"])
    pos_bge_score = float(pos_cand.get("bge_m3_score", 0.0))
    pos_vec = doc_emb_map.get(pos_did)

    nt_aliases = [
        str(a) for a in (aliases or ()) if _nq_norm_text(str(a)) and (not pos_title_norm or _nq_norm_text(str(a)) not in pos_title_norm)
    ]
    gold_alnum = {normalize_alnum_passage_key(str(pos_cand["formatted"]))}
    for c in ranked:
        if str(c["doc_id"]) in gold_doc_ids:
            gold_alnum.add(normalize_alnum_passage_key(str(c["formatted"])))

    band_1_25, band_26_50, band_51_100 = [], [], []
    seen_dids = {pos_did}
    seen_alnum = {normalize_alnum_passage_key(str(pos_cand["formatted"]))}
    for c in ranked:
        did = str(c["doc_id"])
        ak = normalize_alnum_passage_key(str(c["formatted"]))
        if did in seen_dids or ak in seen_alnum or did in gold_doc_ids or int(full_qrels.get(did, 0)) > 0 or ak in gold_alnum:
            continue
        if is_nq and nt_aliases:
            ct_norm = _nq_norm_text(str(c.get("title", "")))
            eff_nt = [a for a in nt_aliases if not ct_norm or _nq_norm_text(a) not in ct_norm]
            c_body = str(c.get("text") if c.get("text") is not None else c["formatted"])
            if eff_nt and contains_short_answer_alias(c_body, eff_nt):
                continue
        if pos_vec is not None and did in doc_emb_map and float(np.dot(pos_vec, doc_emb_map[did])) >= float(dup_cos_threshold):
            continue
        seen_dids.add(did)
        seen_alnum.add(ak)
        r = int(c["bge_m3_rank"])
        if r <= 25:
            band_1_25.append(dict(c))
        elif r <= 50:
            band_26_50.append(dict(c))
        else:
            band_51_100.append(dict(c))

    rng = _pool_rng(seed, f"zpd_1hop_pos::{item_id}")
    rng.shuffle(band_1_25)
    rng.shuffle(band_26_50)
    rng.shuffle(band_51_100)
    chosen_negs = band_1_25[:12] + band_26_50[:7]
    for extra in (band_1_25[12:], band_26_50[7:], band_51_100):
        if len(chosen_negs) >= target_k - 1:
            break
        chosen_negs.extend(extra[: (target_k - 1) - len(chosen_negs)])
    if len(chosen_negs) < target_k - 1:
        return None
    chosen_negs = chosen_negs[: target_k - 1]

    top_neg_sc = max((float(c.get("bge_m3_score", -1e9)) for c in chosen_negs), default=-1e9)
    bge_margin = float(pos_bge_score - top_neg_sc)
    is_trivial = bool(pos_bge_rank == 1 and bge_margin >= float(trivial_margin_threshold))
    drop_title = bool(is_nq and rng.random() < float(title_dropout_prob))

    def _fmt(c: Mapping[str, Any], is_g: bool) -> Dict[str, Any]:
        t = "" if drop_title else str(c.get("title", ""))
        tx = str(c.get("text", c.get("formatted", "")))
        fmt_s = format_passage(t, tx) if (drop_title or "formatted" not in c) else str(c["formatted"])
        did = str(c["doc_id"])
        return {
            "cid": did,
            "doc_id": did,
            "title": t,
            "text": tx,
            "formatted": fmt_s,
            "is_gold": bool(is_g),
            "qrel": int(full_qrels.get(did, 0)),
            "hop_idx": 0 if is_g else None,
            "bm25_rank": int(c.get("bm25_rank", 0)),
            "bm25_score": float(c.get("bm25_score", 0.0)),
            "bge_m3_rank": int(c.get("bge_m3_rank", 0)),
            "bge_m3_score": float(c.get("bge_m3_score", 0.0)),
        }

    cands_out = [_fmt(pos_cand, True)] + [_fmt(c, False) for c in chosen_negs]
    rng.shuffle(cands_out)
    gold_indices = [i for i, c in enumerate(cands_out) if c["is_gold"]]
    return {
        "item_id": item_id,
        "dataset": f"{dataset}_train",
        "question": str(question),
        "answer": str(aliases[0]) if aliases else "",
        "aliases": [str(a) for a in aliases],
        "n_hops": 1,
        "is_onehop": True,
        "sufficient": 1,
        "dropout_mode": "1hop_pos",
        "gold_indices": gold_indices,
        "gold_hop_order": list(gold_indices),
        "bridge_answers": [],
        "bridge_spans": [],
        "full_qrels": {str(k): int(v) for k, v in sorted(full_qrels.items())},
        "candidates": cands_out,
        "meta": {
            "raw_qid": str(raw_qid),
            "source_dataset": str(dataset),
            "bge_pos_rank": int(pos_bge_rank),
            "bge_margin_top1": round(bge_margin, 6),
            "is_trivial_rank1": bool(is_trivial),
            "is_declarative_or_technical": bool(is_declarative_or_technical_query(question)),
            "title_prefix_dropped": bool(drop_title),
        },
    }


def _select_stratified_1hop_pos(
    pools: Sequence[Dict[str, Any]],
    target_n: int,
    max_trivial_frac: float = 0.25,
    min_decl_frac: float = 0.0,
    seed: int = 20261211,
) -> List[Dict[str, Any]]:
    if len(pools) < target_n:
        raise RuntimeError(f"Insufficient eligible 1hop_pos pools: {len(pools)} < {target_n}")
    ordered = sorted(pools, key=lambda it: _sha256_str(f"strat_pos::{seed}::{it['item_id']}"))
    max_triv = int(math.floor(max_trivial_frac * target_n))
    min_decl = int(math.ceil(min_decl_frac * target_n))
    b_zd = [it for it in ordered if (not it["meta"]["is_trivial_rank1"]) and it["meta"]["is_declarative_or_technical"]]
    b_zw = [it for it in ordered if (not it["meta"]["is_trivial_rank1"]) and (not it["meta"]["is_declarative_or_technical"])]
    b_td = [it for it in ordered if it["meta"]["is_trivial_rank1"] and it["meta"]["is_declarative_or_technical"]]
    b_tw = [it for it in ordered if it["meta"]["is_trivial_rank1"] and (not it["meta"]["is_declarative_or_technical"])]

    selected: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def _take(bucket: Sequence[Dict[str, Any]], count: int) -> int:
        t = 0
        for it in bucket:
            if t >= count:
                break
            iid = str(it["item_id"])
            if iid not in seen:
                seen.add(iid)
                selected.append(it)
                t += 1
        return t

    d_z = _take(b_zd, min(min_decl, target_n))
    triv_used = _take(b_td, min(min_decl - d_z, max_triv)) if d_z < min_decl else 0
    rem = target_n - len(selected)
    if rem > 0:
        z_rest = sorted([it for it in (b_zd + b_zw) if str(it["item_id"]) not in seen], key=lambda it: _sha256_str(f"strat_zpd_fill::{seed}::{it['item_id']}"))
        _take(z_rest, rem)
    rem = target_n - len(selected)
    if rem > 0:
        t_rest = sorted([it for it in (b_td + b_tw) if str(it["item_id"]) not in seen], key=lambda it: _sha256_str(f"strat_triv_fill::{seed}::{it['item_id']}"))
        _take(t_rest, min(rem, max(0, max_triv - triv_used)))
    rem = target_n - len(selected)
    if rem > 0:
        _take([it for it in ordered if str(it["item_id"]) not in seen], rem)
    return selected


def build_v21_train_banks(
    data_v21_dir: Path,
    eval_pools_dir: Path,
    onehop_out: Path,
    multihop_out: Path,
    manifest_path: Path,
    device: str = "cuda:0",
    n_workers: int = 16,
    bge_batch_size: int = 256,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build Scry 2.1 1-hop ZPD bank (`16,000`) and multi-hop replay bank offline."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    t0 = time.time()

    train_raw_dir = data_v21_dir / "train_raw"
    forbidden_ids, forbidden_qkeys, forbidden_mh_titles, forbidden_mh_para_keys, forbidden_mh_pairs = (
        collect_forbidden_ids_and_questions(manifest_path=manifest_path, eval_pools_dir=eval_pools_dir)
    )

    nq_aligned_cache = train_raw_dir / "nq_train_bm25_top100_aligned_v3.jsonl.gz"
    if nq_aligned_cache.is_file():
        nq_bm25_rows = [json.loads(line) for line in gzip.open(nq_aligned_cache, "rt", encoding="utf-8") if line.strip()]
    else:
        nq_raw_list = json.loads((train_raw_dir / "nq_train_queries_qrels.json").read_text(encoding="utf-8"))
        _, _, bm25_hits = run_nq_global_bm25_top100(
            data_v21_dir / "nq" / "corpus.jsonl",
            [(str(r["qid"]), str(r["query"])) for r in nq_raw_list],
            top_k=100,
            n_workers=n_workers,
        )
        nq_raw_bm25 = [
            {
                "qid": str(r["qid"]),
                "query": str(r["query"]),
                "full_qrels": r["full_qrels"],
                "aliases": r.get("aliases") or [],
                "candidates_bm25_100": [
                    {
                        "doc_id": str(h["doc_id"]),
                        "title": str(h.get("title", "")),
                        "text": str(h.get("text", "")),
                        "formatted": str(h["formatted"]),
                        "bm25_rank": idx,
                        "bm25_score": float(h["bm25_score"]),
                    }
                    for idx, h in enumerate(bm25_hits.get(str(r["qid"]), [])[:100], start=1)
                ],
            }
            for r in nq_raw_list
            if len(bm25_hits.get(str(r["qid"]), [])) >= 100
        ]
        needed_pids = {str(pid) for r in nq_raw_bm25 for pid in (r.get("full_qrels") or {}).keys()}
        qrel_docs = _resolve_nq_train_zip_qrel_docs(train_raw_dir / "nq_train" / "nq-train.zip", needed_pids)
        nq_bm25_rows = _align_nq_train_bm25_qrels_to_beir(nq_raw_bm25, qrel_docs)
        with gzip.open(nq_aligned_cache, "wt", encoding="utf-8") as gz:
            for r in nq_bm25_rows:
                gz.write(json.dumps(r, separators=(",", ":")) + "\n")

    marco_clean_cache = train_raw_dir / "msmarco_train_bm25_top100_clean.jsonl.gz"
    if marco_clean_cache.is_file():
        marco_bm25_rows = [json.loads(line) for line in gzip.open(marco_clean_cache, "rt", encoding="utf-8") if line.strip()]
    else:
        raw_marco = [
            json.loads(line)
            for line in gzip.open(train_raw_dir / "msmarco_train_top100.jsonl.gz", "rt", encoding="utf-8")
            if line.strip()
        ]
        marco_bm25_rows = _clean_and_rerank_msmarco_train_bm25(raw_marco, top_k=100)
        with gzip.open(marco_clean_cache, "wt", encoding="utf-8") as gz:
            for r in marco_bm25_rows:
                gz.write(json.dumps(r, separators=(",", ":")) + "\n")

    import torch
    from scry.eval.baselines import BGEM3PoolPredictor

    def _score_and_build_domain(
        dataset: str,
        rows: Sequence[Dict[str, Any]],
        bge: Any,
        target_pos: int,
        target_neg: int,
        min_decl: float,
        title_drop: float,
    ) -> List[Dict[str, Any]]:
        doc_text_by_id: Dict[str, str] = {}
        for r in rows:
            for c in r["candidates_bm25_100"]:
                did = str(c["doc_id"])
                if did not in doc_text_by_id:
                    doc_text_by_id[did] = str(c.get("formatted") or format_passage(str(c.get("title", "")), str(c.get("text", ""))))
        doc_ids = list(doc_text_by_id.keys())
        q_embs = bge.encode_texts([str(r["query"]) for r in rows], batch_size=bge_batch_size, max_length=128)
        d_embs = bge.encode_texts([doc_text_by_id[d] for d in doc_ids], batch_size=bge_batch_size, max_length=512)
        doc_idx = {d: i for i, d in enumerate(doc_ids)}
        doc_emb_map = {d: d_embs[i] for i, d in enumerate(doc_ids)}

        scored_rows: List[Dict[str, Any]] = []
        eligible_pos: List[Dict[str, Any]] = []
        for qi, row in enumerate(rows):
            d_indices = [doc_idx[str(c["doc_id"])] for c in row["candidates_bm25_100"]]
            scs = (d_embs[d_indices] @ q_embs[qi]).tolist()
            cands_sc = []
            for c, sc in zip(row["candidates_bm25_100"], scs):
                did = str(c["doc_id"])
                c_out = dict(c)
                c_out["formatted"] = doc_text_by_id[did]
                c_out["bge_m3_score"] = float(sc)
                cands_sc.append(c_out)
            order = sorted(range(len(cands_sc)), key=lambda i: (-cands_sc[i]["bge_m3_score"], int(cands_sc[i]["bm25_rank"])))
            for r_1, ci in enumerate(order, start=1):
                cands_sc[ci]["bge_m3_rank"] = r_1
            out_r = dict(row)
            out_r["candidates_bm25_100"] = cands_sc
            scored_rows.append(out_r)
            qrels = out_r.get("full_qrels") or {str(p): 1 for p in (out_r.get("pos_pids") or [])}
            row_al = out_r["non_title_aliases"] if "non_title_aliases" in out_r else (out_r.get("aliases") or ())
            p_item = _build_zpd_1hop_pos_pool(
                dataset=dataset,
                raw_qid=str(out_r["qid"]),
                question=str(out_r["query"]),
                bm25_top100_cands=cands_sc,
                full_qrels=qrels,
                doc_emb_map=doc_emb_map,
                aliases=row_al,
                title_dropout_prob=title_drop,
                seed=seed,
            )
            if p_item is not None:
                eligible_pos.append(p_item)

        pos_pools = _select_stratified_1hop_pos(eligible_pos, target_pos, max_trivial_frac=0.25, min_decl_frac=min_decl, seed=seed)
        used_qids = {str(it["meta"]["raw_qid"]) for it in pos_pools}
        elig_qids = {str(it["meta"]["raw_qid"]) for it in eligible_pos}

        def _has_gold(r: Mapping[str, Any]) -> bool:
            qrs = r.get("full_qrels") or {str(p): 1 for p in (r.get("pos_pids") or [])}
            g = {str(d) for d, rel in qrs.items() if int(rel) > 0}
            return any(str(c["doc_id"]) in g for c in r["candidates_bm25_100"])

        rem_top20 = sorted(
            [r for r in scored_rows if str(r["qid"]) in (elig_qids - used_qids)],
            key=lambda r: _sha256_str(f"neg_pick::{dataset}::{seed}::{r['qid']}"),
        )
        rem_top100 = sorted(
            [r for r in scored_rows if str(r["qid"]) not in elig_qids and str(r["qid"]) not in used_qids and _has_gold(r)],
            key=lambda r: _sha256_str(f"neg_fb::{dataset}::{seed}::{r['qid']}"),
        )

        def _make_neg(r: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
            qrels = r.get("full_qrels") or {str(p): 1 for p in (r.get("pos_pids") or [])}
            c_sorted = sorted(r["candidates_bm25_100"], key=lambda c: int(c["bge_m3_rank"]))
            row_al = r["non_title_aliases"] if "non_title_aliases" in r else (r.get("aliases") or [])
            stub = {
                "item_id": namespace_v21_id(dataset, str(r["qid"])),
                "dataset": str(dataset),
                "question": str(r["query"]),
                "answer": str((r.get("aliases") or [""])[0]),
                "aliases": [str(a) for a in row_al],
                "n_hops": 1,
                "is_onehop": True,
                "full_qrels": {str(k): int(v) for k, v in qrels.items()},
                "candidates": [
                    {**dict(c), "cid": str(c["doc_id"]), "is_gold": int(qrels.get(str(c["doc_id"]), 0)) > 0}
                    for c in c_sorted[:20]
                ],
                "meta": {"raw_qid": str(r["qid"]), "source_dataset": str(dataset)},
            }
            s0, _ = build_denoised_1hop_suff0_pool(stub, r["candidates_bm25_100"], doc_emb_map, target_k=20, shuffle_seed=seed)
            if len(s0["candidates"]) != 20 or len(s0["gold_indices"]) != 0:
                return None
            drng = _pool_rng(seed, f"neg_title_drop::{s0['item_id']}")
            if dataset == "nq" and drng.random() < float(title_drop):
                for c in s0["candidates"]:
                    c["title"] = ""
                    c["formatted"] = format_passage("", str(c.get("text", c["formatted"])))
            s0["dataset"] = f"{dataset}_train"
            s0["dropout_mode"] = "1hop_neg"
            s0["bridge_answers"] = []
            s0["bridge_spans"] = []
            return s0

        neg_pools: List[Dict[str, Any]] = []
        for r in rem_top20 + rem_top100:
            if len(neg_pools) >= target_neg:
                break
            built = _make_neg(r)
            if built is not None:
                neg_pools.append(built)
        if len(neg_pools) != target_neg:
            raise RuntimeError(f"Built {len(neg_pools)}/{target_neg} negative pools for {dataset}")
        return pos_pools + neg_pools

    bge = BGEM3PoolPredictor(
        model_id="BAAI/bge-m3",
        device=device,
        dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
        max_length=512,
        local_files_only=True,
    )
    try:
        marco_1h = _score_and_build_domain("msmarco", marco_bm25_rows, bge, 8960, 2240, 0.36, 0.0)
        nq_1h = _score_and_build_domain("nq", nq_bm25_rows, bge, 3840, 960, 0.0, 0.30)
    finally:
        del bge
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    onehop_bank = marco_1h + nq_1h

    def _strip_suffix(iid: str) -> str:
        return re.sub(r"__(?:v2rebal\d+|udrop1_\d+|hpcomp_(?:pos|drop1))$", "", str(iid))

    def _mh_clean(it: Mapping[str, Any]) -> bool:
        iid = str(it["item_id"])
        base_id = _strip_suffix(iid)
        src_id = str((it.get("meta") or {}).get("source_item_id", ""))
        qk = normalize_question_key(str(it["question"]))
        if iid in forbidden_ids or base_id in forbidden_ids or (src_id and src_id in forbidden_ids) or qk in forbidden_qkeys:
            return False
        it_pairs, it_txts = extract_gold_paragraph_fingerprints([it])
        return not ((it_pairs & forbidden_mh_pairs) or (it_txts & forbidden_mh_para_keys))

    v2_rebal_items, _ = build_rebalanced_prefix_schedule(seed=42, target_k=20)
    rebal_mh = []
    for it in v2_rebal_items:
        if str(it["dataset"]) == "musique_train" and int(it["n_hops"]) >= 2:
            rec = copy.deepcopy(it)
            rec["is_onehop"] = False
            if _mh_clean(rec):
                rebal_mh.append(rec)

    msq_train_clean = [it for it in load_musique_pools("train", target_k=20, seed=42) if _mh_clean(it)]
    pool_3h = [it for it in msq_train_clean if int(it["n_hops"]) == 3]
    pool_4h = [it for it in msq_train_clean if int(it["n_hops"]) == 4]
    msq_corpus, msq_bm25 = _build_corpus_and_bm25_from_items(msq_train_clean, only_distractors=True)
    rng_m = random.Random(int(seed) * 10007 + 77)
    o3, o4 = list(range(len(pool_3h))), list(range(len(pool_4h)))
    rng_m.shuffle(o3)
    rng_m.shuffle(o4)
    msq_udrop1_raw: List[Dict[str, Any]] = []
    for tag, src_p, order, want in (("3h", pool_3h, o3, 1500), ("4h", pool_4h, o4, 1000)):
        for draw_i in range(want):
            orig = src_p[order[draw_i % len(order)]]
            nh = int(orig["n_hops"])
            drng = _pool_rng(seed, f"msq_udrop1::{tag}::{draw_i}::{orig['item_id']}")
            drop_hop = drng.randrange(0, nh)
            meta = dict(orig.get("meta") or {})
            hbi = [(int(h), str(a), str(nt)) for h, a, nt in (meta.get("_hop_bridge_info") or [])]
            kept, ex_keys = [], set()
            g_titles = set(forbidden_mh_titles)
            for c in orig["candidates"]:
                t, txt = str(c["title"]), str(c["text"])
                if c.get("is_gold"):
                    g_titles.add(norm_title(t))
                    if (int(c["hop_idx"]) if c.get("hop_idx") is not None else -1) != drop_hop:
                        kept.append(copy.deepcopy(c))
                        ex_keys.add(_norm_para_key(t, txt))
                else:
                    kept.append(copy.deepcopy(c))
                    ex_keys.add(_norm_para_key(t, txt))
            if len(kept) < 20:
                kept.extend(
                    _select_backfill_distractors(
                        str(orig["question"]), 20 - len(kept), ex_keys, g_titles, forbidden_mh_para_keys, msq_bm25, msq_corpus, drng
                    )
                )
            kept = kept[:20]
            drng.shuffle(kept)
            meta["dropped_hops"] = [int(drop_hop)]
            meta["source_item_id"] = str(orig["item_id"])
            rec = _finalize_item(
                item_id=f"{orig['item_id']}__udrop1_{draw_i}",
                dataset="musique_train",
                question=str(orig["question"]),
                answer=str(orig["answer"]),
                aliases=list(orig.get("aliases") or []),
                n_hops=nh,
                candidates=kept,
                hop_bridge_info=hbi,
                dropout_mode="drop_1_hop",
                meta=meta,
            )
            rec["sufficient"] = 0
            rec["is_onehop"] = False
            msq_udrop1_raw.append(rec)
    msq_udrop1 = apply_frontier_only_bridge_spans(msq_udrop1_raw)

    hp_train_20k, _ = load_hotpotqa_train_20k(seed=42, n_items=20000, target_k=20)
    clean_comp: List[Dict[str, Any]] = []
    for it in hp_train_20k:
        if str((it.get("meta") or {}).get("question_type", "")).lower() != "comparison":
            continue
        if not _mh_clean(it):
            continue
        gold_c = [c for c in it["candidates"] if c.get("is_gold")]
        if len(gold_c) == 2 and all(norm_title(str(gc.get("title", ""))) not in forbidden_mh_titles for gc in gold_c):
            clean_comp.append(it)
    hp_corpus, hp_bm25 = _build_corpus_and_bm25_from_items(clean_comp, only_distractors=True)
    hp_ord = sorted(clean_comp, key=lambda it: _sha256_str(f"hp_comp::{seed}::{it['item_id']}"))
    n_pos = min(1250, len(hp_ord))
    n_neg = min(2500 - n_pos, len(hp_ord))
    hp_raw: List[Dict[str, Any]] = []
    for idx, orig in enumerate(hp_ord[:n_pos]):
        rec = copy.deepcopy(orig)
        rec["item_id"] = f"{orig['item_id']}__hpcomp_pos"
        rec["dataset"] = "hotpotqa_comparison_train"
        rec["sufficient"] = 1
        rec["is_onehop"] = False
        rec["dropout_mode"] = "full"
        cands = [copy.deepcopy(c) for c in rec["candidates"][:20]]
        _pool_rng(seed, f"hpcomp_pos::{idx}::{orig['item_id']}").shuffle(cands)
        rec["candidates"] = cands
        rec["gold_indices"] = [i for i, c in enumerate(cands) if c.get("is_gold")]
        rec["gold_hop_order"] = sorted(rec["gold_indices"], key=lambda i: int(cands[i].get("hop_idx") or 0))
        hp_raw.append(rec)
    neg_src = hp_ord[n_pos : n_pos + n_neg] if len(hp_ord) >= n_pos + n_neg else hp_ord[:n_neg]
    for idx, orig in enumerate(neg_src):
        drng = _pool_rng(seed, f"hpcomp_neg::{idx}::{orig['item_id']}")
        drop_hop = drng.randrange(0, 2)
        meta = dict(orig.get("meta") or {})
        hbi = [(int(h), str(a), str(nt)) for h, a, nt in (meta.get("_hop_bridge_info") or [])]
        kept, ex_keys = [], set()
        g_titles = set(forbidden_mh_titles)
        g_seen = 0
        for c in orig["candidates"]:
            t, txt = str(c["title"]), str(c["text"])
            if c.get("is_gold"):
                g_titles.add(norm_title(t))
                h_i = int(c["hop_idx"]) if c.get("hop_idx") is not None else g_seen
                g_seen += 1
                if h_i != drop_hop:
                    kept.append(copy.deepcopy(c))
                    ex_keys.add(_norm_para_key(t, txt))
            else:
                kept.append(copy.deepcopy(c))
                ex_keys.add(_norm_para_key(t, txt))
        if len(kept) < 20:
            kept.extend(
                _select_backfill_distractors(
                    str(orig["question"]), 20 - len(kept), ex_keys, g_titles, forbidden_mh_para_keys, hp_bm25, hp_corpus, drng
                )
            )
        kept = kept[:20]
        drng.shuffle(kept)
        meta["dropped_hops"] = [int(drop_hop)]
        meta["source_item_id"] = str(orig["item_id"])
        rec = _finalize_item(
            item_id=f"{orig['item_id']}__hpcomp_drop1",
            dataset="hotpotqa_comparison_train",
            question=str(orig["question"]),
            answer=str(orig["answer"]),
            aliases=list(orig.get("aliases") or []),
            n_hops=2,
            candidates=kept,
            hop_bridge_info=hbi,
            dropout_mode="drop_1_hop",
            meta=meta,
        )
        rec["sufficient"] = 0
        rec["is_onehop"] = False
        hp_raw.append(rec)
    hp_comp = apply_frontier_only_bridge_spans(hp_raw)
    multihop_bank = rebal_mh + msq_udrop1 + hp_comp

    assert_pool_v21_locks(onehop_bank, context="v21_train_1hop", manifest_path=manifest_path)
    assert_pool_v21_locks(multihop_bank, context="v21_train_multihop", manifest_path=manifest_path)
    assert_constant_pool_size(onehop_bank, expected_k=20, context="v21_train_1hop")
    assert_constant_pool_size(multihop_bank, expected_k=20, context="v21_train_multihop")
    if any("2wiki" in str(it.get("dataset", "")).lower() for it in multihop_bank):
        raise RuntimeError("2Wiki item leaked into multi-hop continuation bank")
    for ref_items in (
        load_musique_pools("validation", target_k=20, seed=42),
        load_hotpotqa_val_500(seed=42, target_k=20),
        load_2wiki_varcard_dev_pools(seed=42, target_k=20),
        load_2wiki_dev_500_1500(seed=42, target_k=20),
    ):
        assert_zero_gold_paragraph_overlap(multihop_bank, ref_items, context="v21_train_mh_vs_dev")

    _write_json_compact(onehop_out, onehop_bank)
    _write_json_compact(multihop_out, multihop_bank)
    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "onehop_bank_path": str(onehop_out),
        "onehop_count": len(onehop_bank),
        "multihop_bank_path": str(multihop_out),
        "multihop_count": len(multihop_bank),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Download raw benchmarks and build Scry 2.1 eval pools and training banks.")
    p.add_argument("--all", action="store_true", help="Run --download-raw, --build-eval-pools, and --build-train-banks.")
    p.add_argument("--download-raw", action="store_true", help="Download public benchmark archives and HF snapshots.")
    p.add_argument("--build-eval-pools", action="store_true", help="Build non-sealed dev and calibration pools offline.")
    p.add_argument("--build-train-banks", action="store_true", help="Build 1-hop ZPD and multi-hop continuation banks.")
    p.add_argument("--data-v21-dir", type=Path, default=None, help="Raw v2.1 archive cache directory (default: <SCRY_DATA_CACHE>/v21).")
    p.add_argument("--eval-pools-dir", type=Path, default=None, help="Output directory for dev/calibration pools (default: <SCRY_DATA_CACHE>/v21_eval_pools).")
    p.add_argument("--onehop-out", type=Path, default=None, help="Output JSON for 16,000 1-hop pools (default: <SCRY_DATA_CACHE>/v21_stage1_1hop_bank.json).")
    p.add_argument("--multihop-out", type=Path, default=None, help="Output JSON for multi-hop replay pools (default: <SCRY_DATA_CACHE>/v21_stage1_multihop_bank.json).")
    p.add_argument("--manifest-path", type=Path, default=None, help="Path to v21_split_manifest.json.")
    p.add_argument("--write-split-manifest", action="store_true", help="Write recomputed split manifest instead of asserting parity against existing file.")
    p.add_argument("--force-download", action="store_true", help="Re-download archives even when cached on disk.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--bge-batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    if not (args.all or args.download_raw or args.build_eval_pools or args.build_train_banks):
        build_arg_parser().error("Specify at least one of --all, --download-raw, --build-eval-pools, or --build-train-banks.")

    data_v21_dir = args.data_v21_dir if args.data_v21_dir is not None else get_v21_data_cache_dir()
    eval_pools_dir = args.eval_pools_dir if args.eval_pools_dir is not None else (get_data_cache_dir() / "v21_eval_pools")
    onehop_out = args.onehop_out if args.onehop_out is not None else (get_data_cache_dir() / "v21_stage1_1hop_bank.json")
    multihop_out = args.multihop_out if args.multihop_out is not None else (get_data_cache_dir() / "v21_stage1_multihop_bank.json")
    manifest_path = args.manifest_path if args.manifest_path is not None else resolve_split_manifest_path("v21_split_manifest.json")

    if args.all or args.download_raw:
        dl = download_all_v21_raw(data_v21_dir, manifest_path=manifest_path, eval_pools_dir=eval_pools_dir, force=bool(args.force_download))
        print(f"[build_v21_banks_and_pools] Raw download complete: {dl}", flush=True)
    if args.all or args.build_eval_pools:
        ev = build_v21_eval_pools(
            data_v21_dir=data_v21_dir,
            eval_pools_dir=eval_pools_dir,
            manifest_path=manifest_path,
            device=args.device,
            n_workers=int(args.workers),
            bge_batch_size=int(args.bge_batch_size),
            write_split_manifest=bool(args.write_split_manifest),
        )
        print(f"[build_v21_banks_and_pools] Eval pools built -> {ev['eval_pools_dir']} ({ev['elapsed_sec']}s)", flush=True)
    if args.all or args.build_train_banks:
        tb = build_v21_train_banks(
            data_v21_dir=data_v21_dir,
            eval_pools_dir=eval_pools_dir,
            onehop_out=onehop_out,
            multihop_out=multihop_out,
            manifest_path=manifest_path,
            device=args.device,
            n_workers=int(args.workers),
            bge_batch_size=int(args.bge_batch_size),
            seed=int(args.seed),
        )
        print(f"[build_v21_banks_and_pools] Train banks built: {tb}", flush=True)


if __name__ == "__main__":
    main()
