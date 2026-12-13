"""Regime B: Deterministic 2Wiki (~398.4K-passage) Open-Corpus Bank & Dual Retrievers (BM25 + BGE-M3).

Strictly enforces the un-bypassable `reserve_half2` SHA-256 lock (`764c8d83...`) so zero
`reserve_half2` questions or passages are ever read or materialized during Stage 0 / Stage 1.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from scry.config import get_data_cache_dir as _cfg_get_data_cache_dir
from scry.data.adasparse import ADA_CFG, terms_from_kept
from scry.data.bm25 import FastSparseBM25, search_bm25_topL_scores
from scry.data.locks import (
    assert_no_id_overlap,
    assert_no_reserve_half2,
    get_dev_1500_ids,
    get_reserve_half2_ids,
)

DEFAULT_SCRY_DATA_CACHE = _cfg_get_data_cache_dir()


def get_data_cache_dir(subdir: Optional[str] = None) -> Path:
    return _cfg_get_data_cache_dir(subdir)


def norm_title(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(s).lower())).strip()


def format_passage(title: str, text: str) -> str:
    t = str(title).strip()
    body = " ".join(str(text).strip().split())
    return f"{t}: {body}" if t else body


def normalize_alnum_passage_key(fp: str) -> str:
    """Canonical lowercase alphanumeric key for whitespace/punctuation-invariant passage deduplication."""
    return re.sub(r"[^a-z0-9]+", "", str(fp).lower())


def extract_passage_title(formatted_passage: str) -> str:
    if ":" in formatted_passage:
        return formatted_passage.split(":", 1)[0].strip()
    return formatted_passage.split("\n", 1)[0].strip()


def classify_answer_type(answer: str) -> str:
    s = str(answer).strip().lower()
    if s in ("yes", "no"):
        return "yes_no"
    if re.search(r"\d", s):
        return "number_or_date"
    return "entity_or_other"


def load_2wiki_dev_open_corpus_bank(
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load or build the deterministic `dev_1500` + `train` 2Wiki open-corpus bank (~398.4K passages).

    Verifies exact alignment with `dev_1500_ids` and ZERO `reserve_half2` IDs.
    """
    dev_ids = get_dev_1500_ids()
    assert_no_reserve_half2(dev_ids, context="2wiki_dev_1500_manifest")

    candidate_paths: List[Path] = []
    if cache_path is not None:
        candidate_paths.append(Path(cache_path))
    scry_bank_p = get_data_cache_dir("banks") / "2wiki_native_dev_bank.pt"
    candidate_paths.append(scry_bank_p)

    for p in candidate_paths:
        if p.exists():
            pkg = torch.load(p, map_location="cpu", weights_only=False)
            meta_ids = [str(m["item_id"]) for m in pkg["meta"]]
            assert_no_reserve_half2(meta_ids, context=f"2wiki_dev_bank:{p}")
            if meta_ids != dev_ids:
                raise RuntimeError(f"2Wiki dev bank meta IDs mismatch dev_1500_ids at {p}")
            return pkg

    # Deterministic rebuild from cached HF dataset (strictly dev_1500 + train; reserve_half2 dropped).
    from datasets import load_dataset

    t0 = time.time()
    locked_reserve = get_reserve_half2_ids()
    dev_id_order = {iid: idx for idx, iid in enumerate(dev_ids)}

    w2_hf = load_dataset("framolfese/2WikiMultihopQA")
    ds_val = w2_hf["validation"]
    selected_rows: List[Tuple[int, Dict[str, Any]]] = []
    for ex in ds_val:
        iid = str(ex["id"])
        if iid in locked_reserve:
            continue
        if iid in dev_id_order:
            selected_rows.append((dev_id_order[iid], ex))
    selected_rows.sort(key=lambda x: x[0])

    assert_no_reserve_half2([str(ex["id"]) for _, ex in selected_rows], context="2wiki_dev_rebuild")

    bank_passages: List[str] = []
    seen_exact: Dict[str, int] = {}

    def _add(t: str, txt: str) -> int:
        fp = format_passage(t, txt)
        if fp not in seen_exact:
            seen_exact[fp] = len(bank_passages)
            bank_passages.append(fp)
        return seen_exact[fp]

    meta: List[Dict[str, Any]] = []
    hard_distractors: List[Tuple[str, str]] = []
    for _, ex in selected_rows:
        ctx = ex["context"]
        t_to_txt = {t: " ".join(s) for t, s in zip(ctx["title"], ctx["sentences"])}
        sf_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
        q_str = str(ex["question"]).strip()
        q_norm = norm_title(q_str)
        t_a, t_b = sf_titles[0], sf_titles[1]
        txt_a, txt_b = t_to_txt[t_a], t_to_txt[t_b]
        a_in_q = bool(norm_title(t_a) and norm_title(t_a) in q_norm)
        b_in_q = bool(norm_title(t_b) and norm_title(t_b) in q_norm)
        a_in_b = bool(norm_title(t_a) and norm_title(t_a) in norm_title(txt_b))
        b_in_a = bool(norm_title(t_b) and norm_title(t_b) in norm_title(txt_a))
        if b_in_q and not a_in_q:
            t1, txt1, t2, txt2, is_verb = t_b, txt_b, t_a, txt_a, a_in_b
        elif a_in_q and not b_in_q:
            t1, txt1, t2, txt2, is_verb = t_a, txt_a, t_b, txt_b, b_in_a
        elif a_in_b and not b_in_a:
            t1, txt1, t2, txt2, is_verb = t_b, txt_b, t_a, txt_a, True
        else:
            t1, txt1, t2, txt2, is_verb = t_a, txt_a, t_b, txt_b, b_in_a
        g1, g2 = _add(t1, txt1), _add(t2, txt2)
        for t, txt in t_to_txt.items():
            if t not in (t1, t2):
                hard_distractors.append((t, txt))
        ans = str(ex["answer"]).strip()
        meta.append(
            {
                "item_id": str(ex["id"]),
                "question_type": str(ex["type"]),
                "question": q_str,
                "answer": ans,
                "aliases": [ans],
                "answer_type": classify_answer_type(ans),
                "bridge_answer": t2,
                "hop1_title": t1,
                "hop2_title": t2,
                "is_verbatim_bridge": bool(is_verb),
                "gold_bank_pair": [g1, g2],
            }
        )

    for t, txt in hard_distractors:
        _add(t, txt)
    base_len = len(bank_passages)

    for ex in w2_hf["train"]:
        ctx = ex["context"]
        for t, s in zip(ctx["title"], ctx["sentences"]):
            _add(t, " ".join(s))

    passage_norm_titles = [norm_title(extract_passage_title(p)) for p in bank_passages]
    pkg = {
        "meta": meta,
        "bank_passages": bank_passages,
        "passage_norm_titles": passage_norm_titles,
        "base_12k_len": base_len,
        "total_bank_len": len(bank_passages),
    }
    target_p = Path(cache_path) if cache_path is not None else scry_bank_p
    target_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pkg, target_p)
    print(
        f"[2Wiki Open-Corpus Bank] Built {len(bank_passages):,} passages for {len(meta)} dev items "
        f"in {time.time() - t0:.1f}s -> {target_p}",
        flush=True,
    )
    return pkg


def get_2wiki_dev_slice(
    pkg: Dict[str, Any],
    start: int = 500,
    end: int = 1500,
) -> List[Dict[str, Any]]:
    """Return the verified zero-shot dev slice `2Wiki[500:1500]` (`N = 1,000`)."""
    sl = list(pkg["meta"][start:end])
    assert_no_reserve_half2([str(m["item_id"]) for m in sl], context=f"2wiki_dev[{start}:{end}]")
    return sl


def get_2wiki_cal_slice(
    pkg: Dict[str, Any],
    start: int = 0,
    end: int = 500,
) -> List[Dict[str, Any]]:
    """Return the verified open-corpus calibration slice `2Wiki[:500]` (`N = 500`).

    Hard-asserts:
      1. `0 <= start < end <= 500` (strictly disjoint index range from `2Wiki[500:1500]`).
      2. ZERO overlap with sealed `reserve_half2` (`N = 2,643`, SHA-256 `764c8d83...`).
      3. ZERO item-ID overlap with `2Wiki[500:1500]` (`get_2wiki_dev_slice`).
    """
    if not (0 <= int(start) < int(end) <= 500):
        raise ValueError(f"2Wiki calibration slice must satisfy 0 <= start < end <= 500, got [{start}:{end}]")
    cal_sl = list(pkg["meta"][int(start) : int(end)])
    dev_sl = get_2wiki_dev_slice(pkg, start=500, end=1500)
    cal_ids = [str(m["item_id"]) for m in cal_sl]
    dev_ids = [str(m["item_id"]) for m in dev_sl]
    assert_no_reserve_half2(cal_ids, context=f"2wiki_cal[{start}:{end}]")
    assert_no_id_overlap(cal_ids, dev_ids, label_a=f"2wiki_cal[{start}:{end}]", label_b="2wiki_dev[500:1500]")
    return cal_sl


class DenseBGEM3Index:
    """Exact inner-product / cosine dense retriever over L2-normalized BGE-M3 fp16 passage embeddings."""

    def __init__(
        self,
        embeddings_path: Path,
        device: Optional[str] = None,
        chunk_size: int = 65536,
    ):
        self.embeddings_path = Path(embeddings_path)
        if not self.embeddings_path.exists():
            raise FileNotFoundError(
                f"BGE-M3 bank embeddings not found at {self.embeddings_path}. "
                "Run `scripts/build_open_corpus_banks.py` on GPU first."
            )
        self.chunk_size = int(chunk_size)
        if self.embeddings_path.suffix == ".npy":
            self._mmap = np.load(self.embeddings_path, mmap_mode="r")
            self.n_docs, self.dim = int(self._mmap.shape[0]), int(self._mmap.shape[1])
            self._gpu_tensor: Optional[torch.Tensor] = None
        else:
            t = torch.load(self.embeddings_path, map_location="cpu", weights_only=False)
            if isinstance(t, dict) and "embeddings" in t:
                t = t["embeddings"]
            self._mmap = t.numpy() if torch.is_tensor(t) else np.asarray(t)
            self.n_docs, self.dim = int(self._mmap.shape[0]), int(self._mmap.shape[1])
            self._gpu_tensor = None

        self.device = torch.device(device) if device else torch.device("cpu")
        if self.device.type == "cuda":
            # ~398K x 1024 x 2B = ~816 MB on 96 GB GPU -> instant exact matmul search!
            self._gpu_tensor = torch.from_numpy(np.array(self._mmap, dtype=np.float16, copy=True)).to(self.device)

    @torch.inference_mode()
    def search_vectors_topk(
        self,
        query_vecs: np.ndarray,
        k: int = 50,
        exclude: Optional[Sequence[Sequence[int]]] = None,
    ) -> Tuple[List[List[int]], List[List[float]]]:
        """Search a batch of L2-normalized query vectors `[Q, D]` -> `(top_ids, top_scores)`."""
        q = np.asarray(query_vecs, dtype=np.float32)
        if q.ndim == 1:
            q = q[None, :]
        norms = np.linalg.norm(q, axis=1, keepdims=True)
        q = q / np.maximum(norms, 1e-12)
        n_q = q.shape[0]
        k_eff = min(int(k), self.n_docs)
        extra = max((len(ex) for ex in exclude), default=0) if exclude is not None else 0
        k_fetch = min(self.n_docs, k_eff + extra)

        if self._gpu_tensor is not None:
            q_t = torch.from_numpy(q).to(device=self.device, dtype=torch.float16)
            scores_all = torch.matmul(q_t, self._gpu_tensor.T).float()
            if exclude is not None:
                for qi, ex in enumerate(exclude):
                    if ex:
                        ex_t = torch.tensor(list(ex), dtype=torch.long, device=self.device)
                        scores_all[qi, ex_t] = -1e9
            vals, idxs = torch.topk(scores_all, k=k_eff, dim=-1, largest=True, sorted=True)
            return idxs.cpu().tolist(), vals.cpu().tolist()

        # Exact chunked CPU search
        top_ids_out: List[List[int]] = []
        top_sc_out: List[List[float]] = []
        best_sc = np.full((n_q, k_fetch), -1e9, dtype=np.float32)
        best_id = np.full((n_q, k_fetch), -1, dtype=np.int64)
        for st in range(0, self.n_docs, self.chunk_size):
            ed = min(self.n_docs, st + self.chunk_size)
            block = np.asarray(self._mmap[st:ed], dtype=np.float32)
            sc = q @ block.T  # [Q, B]
            c_k = min(k_fetch, ed - st)
            part = np.argpartition(sc, -c_k, axis=1)[:, -c_k:]
            row_idx = np.arange(n_q)[:, None]
            part_sc = sc[row_idx, part]
            part_id = part + st

            merged_sc = np.concatenate([best_sc, part_sc], axis=1)
            merged_id = np.concatenate([best_id, part_id], axis=1)
            m_part = np.argpartition(merged_sc, -k_fetch, axis=1)[:, -k_fetch:]
            best_sc = merged_sc[row_idx, m_part]
            best_id = merged_id[row_idx, m_part]

        for qi in range(n_q):
            ex_set = set(int(x) for x in exclude[qi]) if (exclude is not None and exclude[qi]) else set()
            pairs = [
                (int(best_id[qi, j]), float(best_sc[qi, j]))
                for j in range(k_fetch)
                if int(best_id[qi, j]) >= 0 and int(best_id[qi, j]) not in ex_set
            ]
            pairs.sort(key=lambda x: (-x[1], x[0]))
            pairs = pairs[:k_eff]
            top_ids_out.append([d for d, _ in pairs])
            top_sc_out.append([s for _, s in pairs])
        return top_ids_out, top_sc_out


def format_turn2_dense_query(
    question: str,
    bridge_terms: Sequence[Tuple[str, float]],
    max_terms: int = 8,
) -> str:
    """Format `Q + AdaSparse(bridge_terms)` string for dense BGE-M3 Turn-2 retrieval."""
    if not bridge_terms:
        return question
    ordered = sorted(bridge_terms, key=lambda x: (-float(x[1]), str(x[0])))[:max_terms]
    added = " ".join(w for w, wt in ordered if str(w).strip() and float(wt) > 0.0)
    return f"{question} {added}".strip() if added else question


def run_turn2_bm25_union(
    question: str,
    turn1_pids: Sequence[int],
    bridge_terms: Sequence[Tuple[str, float]],
    bm25: FastSparseBM25,
    k_turn2: int = 20,
    beta_sparse: float = float(ADA_CFG["beta_sparse"]),
) -> Tuple[List[int], List[int]]:
    """Query `398.4K` BM25 bank with `Q + AdaSparse(bridge_terms)` and return `(turn2_pids, union_pids)`.

    `bridge_terms` may be normalized probabilities (`sum ~ 1.0`, multiplied by `beta_sparse`)
    or already-weighted terms (if `sum > 1.5`, used directly as additive weights alongside `Q` wt=1.0).
    """
    t1_list = [int(x) for x in turn1_pids]
    if bridge_terms:
        tot_w = sum(max(0.0, float(w)) for _, w in bridge_terms)
        if tot_w > 1.5:
            # Already scaled
            tw = terms_from_kept(question, [(str(t), float(w)) for t, w in bridge_terms], beta=1.0)
        else:
            norm_kept = [(str(t), float(w) / max(tot_w, 1e-12)) for t, w in bridge_terms if float(w) > 0.0]
            tw = terms_from_kept(question, norm_kept, beta=beta_sparse)
        res = search_bm25_topL_scores(bm25, tw, L=k_turn2, exclude=t1_list)
        t2_list = [d for d, _ in res[:k_turn2]]
    else:
        t2_list = bm25.search_text_topk(question, k=k_turn2, exclude=t1_list)

    seen = set(t1_list)
    union_list = list(t1_list)
    for d in t2_list:
        if d not in seen:
            seen.add(d)
            union_list.append(d)
    return t2_list, union_list


def save_first_stage_cache(
    path: Path,
    meta: Sequence[Dict[str, Any]],
    top50_ids: Sequence[Sequence[int]],
    retriever_name: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save deterministic Regime B top-50 first-stage pools with ceiling diagnostics."""
    assert_no_reserve_half2([str(m["item_id"]) for m in meta], context=f"first_stage_cache:{retriever_name}")
    rec: Dict[str, Any] = {
        "retriever": retriever_name,
        "n_items": len(meta),
        "item_ids": [str(m["item_id"]) for m in meta],
        "top50_ids": [[int(x) for x in row[:50]] for row in top50_ids],
    }
    ceil20 = []
    ceil50 = []
    for m, row in zip(meta, top50_ids):
        gold_ids = [int(x) for x in (m.get("gold_bank_indices") or m.get("gold_bank_pair") or [])]
        s20 = set(int(x) for x in row[:20])
        s50 = set(int(x) for x in row[:50])
        ceil20.append(int(bool(gold_ids) and all(g in s20 for g in gold_ids)))
        ceil50.append(int(bool(gold_ids) and all(g in s50 for g in gold_ids)))
    rec["ceiling_top20_pct"] = round(100.0 * float(np.mean(ceil20)), 3) if ceil20 else 0.0
    rec["ceiling_top50_pct"] = round(100.0 * float(np.mean(ceil50)), 3) if ceil50 else 0.0
    rec["ceiling_top20_hits"] = ceil20
    rec["ceiling_top50_hits"] = ceil50
    if extra:
        rec["extra"] = extra
        if "bank_size" in extra and extra["bank_size"] is not None:
            rec["bank_size"] = int(extra["bank_size"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return path


def build_or_load_2wiki_cal_bm25_top50(
    pkg: Optional[Dict[str, Any]] = None,
    bm25: Optional[FastSparseBM25] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Build or load cached `BM25(Q)` top-50 pools for the disjoint `2Wiki[:500]` calibration slice."""
    bank_pkg = pkg if pkg is not None else load_2wiki_dev_open_corpus_bank()
    cal_meta = get_2wiki_cal_slice(bank_pkg, start=0, end=500)
    cal_ids = [str(m["item_id"]) for m in cal_meta]

    oc_dir = get_data_cache_dir("open_corpus")
    out_p = Path(cache_path) if cache_path is not None else (oc_dir / "2wiki_0_500_bm25_top50.json")
    if out_p.exists() and not force:
        rec = json.loads(out_p.read_text(encoding="utf-8"))
        assert_no_reserve_half2(rec.get("item_ids") or [], context="2wiki_0_500_bm25_cached")
        if list(rec.get("item_ids") or []) == cal_ids:
            return rec

    bp: Sequence[str] = bank_pkg["bank_passages"]
    bm = bm25 if bm25 is not None else FastSparseBM25(bp, verbose=False)
    top50 = [bm.search_text_topk(str(m["question"]), k=50) for m in cal_meta]
    save_first_stage_cache(
        out_p,
        meta=cal_meta,
        top50_ids=top50,
        retriever_name="bm25",
        extra={"bank_size": len(bp), "slice": [0, 500]},
    )
    return json.loads(out_p.read_text(encoding="utf-8"))


def build_or_load_2wiki_dev_bm25_top50(
    pkg: Optional[Dict[str, Any]] = None,
    bm25: Optional[FastSparseBM25] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Build or load cached `BM25(Q)` top-50 pools for the disjoint `2Wiki[500:1500]` dev slice."""
    bank_pkg = pkg if pkg is not None else load_2wiki_dev_open_corpus_bank()
    dev_meta = get_2wiki_dev_slice(bank_pkg, start=500, end=1500)
    dev_ids = [str(m["item_id"]) for m in dev_meta]

    oc_dir = get_data_cache_dir("open_corpus")
    out_p = Path(cache_path) if cache_path is not None else (oc_dir / "2wiki_500_1500_bm25_top50.json")
    if out_p.exists() and not force:
        rec = json.loads(out_p.read_text(encoding="utf-8"))
        assert_no_reserve_half2(rec.get("item_ids") or [], context="2wiki_500_1500_bm25_cached")
        if list(rec.get("item_ids") or []) == dev_ids:
            return rec

    bp: Sequence[str] = bank_pkg["bank_passages"]
    bm = bm25 if bm25 is not None else FastSparseBM25(bp, verbose=False)
    top50 = [bm.search_text_topk(str(m["question"]), k=50) for m in dev_meta]
    save_first_stage_cache(
        out_p,
        meta=dev_meta,
        top50_ids=top50,
        retriever_name="bm25",
        extra={"bank_size": len(bp), "slice": [500, 1500]},
    )
    return json.loads(out_p.read_text(encoding="utf-8"))


def build_or_load_2wiki_cal_bge_top50(
    pkg: Optional[Dict[str, Any]] = None,
    bge_encoder: Optional[Any] = None,
    device: str = "cpu",
    embeddings_path: Optional[Path] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """1-call helper building/loading cached `BGE-M3(Q)` top-50 pools for `2Wiki[:500]` using cached bank embeddings."""
    bank_pkg = pkg if pkg is not None else load_2wiki_dev_open_corpus_bank()
    cal_meta = get_2wiki_cal_slice(bank_pkg, start=0, end=500)
    cal_ids = [str(m["item_id"]) for m in cal_meta]

    oc_dir = get_data_cache_dir("open_corpus")
    out_p = Path(cache_path) if cache_path is not None else (oc_dir / "2wiki_0_500_bge_m3_top50.json")
    if out_p.exists() and not force:
        rec = json.loads(out_p.read_text(encoding="utf-8"))
        assert_no_reserve_half2(rec.get("item_ids") or [], context="2wiki_0_500_bge_cached")
        if list(rec.get("item_ids") or []) == cal_ids:
            return rec

    emb_p = Path(embeddings_path) if embeddings_path is not None else (oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy")
    enc = bge_encoder
    owns_enc = False
    if enc is None:
        from scry.eval.baselines import BGEM3PoolPredictor

        dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
        enc = BGEM3PoolPredictor(device=device, dtype=dtype, max_length=256)
        owns_enc = True

    q_vecs = enc.encode_texts([str(m["question"]) for m in cal_meta], batch_size=64, max_length=256)
    if owns_enc:
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dense_idx = DenseBGEM3Index(emb_p, device=device)
    top50, _ = dense_idx.search_vectors_topk(q_vecs, k=50)
    save_first_stage_cache(
        out_p,
        meta=cal_meta,
        top50_ids=top50,
        retriever_name="bge_m3",
        extra={"bank_size": len(bank_pkg["bank_passages"]), "slice": [0, 500], "embeddings_path": str(emb_p)},
    )
    return json.loads(out_p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Scry V2 Variable-Cardinality 2Wiki Dev Bank (`|Y+| in {2, 4}`) & MuSiQue (~102K) Bank
# ---------------------------------------------------------------------------


def load_2wiki_varcard_dev_open_corpus_bank(
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build or load the variable-cardinality `2wiki_varcard_dev` (`N=1,000`) + `2Wiki-train` open-corpus bank.

    Strictly loads ONLY `get_2wiki_varcard_dev_ids()` (`500` `comparison` `|Y+|=2` +
    `500` `bridge_comparison` `|Y+|=4`), enforces `assert_v2_locks` (zero `sealed_v2_2wiki_varcard`,
    zero `reserve_half2`, zero `SWE-bench`), and guarantees `100.0%` gold coverage with
    variable-length `gold_bank_indices` (`len in {2, 4}`).
    """
    from scry.data.v2_locks import assert_v2_locks, get_2wiki_varcard_dev_ids

    target_ids = get_2wiki_varcard_dev_ids()
    assert_v2_locks(target_ids, context="2wiki_varcard_dev_bank_manifest")

    target_p = Path(cache_path) if cache_path is not None else (get_data_cache_dir("banks") / "2wiki_varcard_dev_bank.pt")
    if target_p.exists():
        pkg = torch.load(target_p, map_location="cpu", weights_only=False)
        meta_ids = [str(m["item_id"]) for m in pkg["meta"]]
        assert_v2_locks(meta_ids, context=f"2wiki_varcard_dev_bank_cached:{target_p}")
        if meta_ids == target_ids and pkg.get("dedup_mode") == "norm_alnum_v1":
            return pkg

    from datasets import load_dataset

    t0 = time.time()
    target_order = {iid: idx for idx, iid in enumerate(target_ids)}
    w2_hf = load_dataset("framolfese/2WikiMultihopQA")

    selected_rows: List[Tuple[int, Dict[str, Any]]] = []
    for ex in w2_hf["validation"]:
        iid = str(ex["id"])
        if iid in target_order:
            selected_rows.append((target_order[iid], ex))
    selected_rows.sort(key=lambda x: x[0])
    if len(selected_rows) != len(target_ids):
        raise RuntimeError(f"Expected {len(target_ids)} 2wiki_varcard_dev rows, found {len(selected_rows)}")
    assert_v2_locks([str(ex["id"]) for _, ex in selected_rows], context="2wiki_varcard_dev_bank_build")

    bank_passages: List[str] = []
    seen_norm: Dict[str, int] = {}
    seen_exact: set[str] = set()
    n_collapsed_clones = 0

    def _add(t: str, txt: str) -> int:
        nonlocal n_collapsed_clones
        fp = format_passage(t, txt)
        nk = normalize_alnum_passage_key(fp)
        if nk not in seen_norm:
            seen_norm[nk] = len(bank_passages)
            bank_passages.append(fp)
            seen_exact.add(fp)
        elif fp not in seen_exact:
            seen_exact.add(fp)
            n_collapsed_clones += 1
        return seen_norm[nk]

    meta: List[Dict[str, Any]] = []
    distractor_buf: List[Tuple[str, str]] = []
    for _, ex in selected_rows:
        ctx = ex["context"]
        t_to_txt = {str(t).strip(): " ".join(s).strip() for t, s in zip(ctx["title"], ctx["sentences"])}
        sf_titles = [str(t).strip() for t in dict.fromkeys(ex["supporting_facts"]["title"]) if str(t).strip() in t_to_txt]
        qtype = str(ex["type"])
        exp_len = 2 if qtype == "comparison" else 4
        if len(sf_titles) != exp_len:
            raise RuntimeError(f"Unexpected gold title count for {ex['id']} ({qtype}): {len(sf_titles)} != {exp_len}")
        gold_bank_indices = [_add(t, t_to_txt[t]) for t in sf_titles]
        if len(set(gold_bank_indices)) != exp_len:
            raise RuntimeError(
                f"Normalized deduplication collapsed distinct gold passages for {ex['id']} ({qtype}): "
                f"gold_bank_indices={gold_bank_indices}, exp_len={exp_len}"
            )
        sf_set = set(sf_titles)
        for t, txt in t_to_txt.items():
            if t not in sf_set:
                distractor_buf.append((t, txt))
        ans = str(ex["answer"]).strip()
        meta.append(
            {
                "item_id": str(ex["id"]),
                "question_type": qtype,
                "question": str(ex["question"]).strip(),
                "answer": ans,
                "aliases": [ans],
                "answer_type": classify_answer_type(ans),
                "n_hops": len(gold_bank_indices),
                "gold_titles": sf_titles,
                "gold_bank_indices": gold_bank_indices,
            }
        )

    for t, txt in distractor_buf:
        _add(t, txt)
    dev_ctx_len = len(bank_passages)

    # Pool all 2Wiki-train context passages (zero sealed items!)
    train_start_idx = len(bank_passages)
    for ex in w2_hf["train"]:
        ctx = ex["context"]
        for t, s in zip(ctx["title"], ctx["sentences"]):
            _add(str(t).strip(), " ".join(s).strip())

    # Verify 100.0% gold coverage & exact cardinality preservation
    for m in meta:
        g_ids = [int(g) for g in m["gold_bank_indices"]]
        exp_len = 2 if m["question_type"] == "comparison" else 4
        if len(set(g_ids)) != exp_len:
            raise RuntimeError(f"Invalid gold_bank_indices cardinality for {m['item_id']}: {g_ids} (exp {exp_len})")
        if any(not (0 <= g < len(bank_passages)) for g in g_ids):
            raise RuntimeError(f"Out-of-range gold_bank_indices for {m['item_id']}")

    pkg = {
        "meta": meta,
        "bank_passages": bank_passages,
        "dev_ctx_len": dev_ctx_len,
        "train_start_idx": train_start_idx,
        "total_bank_len": len(bank_passages),
        "gold_coverage_pct": 100.0,
        "dedup_mode": "norm_alnum_v1",
        "n_collapsed_clones": int(n_collapsed_clones),
    }
    target_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = target_p.with_name(f".{target_p.name}.tmp.{os.getpid()}")
    torch.save(pkg, tmp_p)
    os.replace(tmp_p, target_p)
    print(
        f"[2Wiki VarCard Dev Bank] Built {len(bank_passages):,} passages "
        f"(dedup_mode=norm_alnum_v1, collapsed={n_collapsed_clones:,} clones) for {len(meta)} items "
        f"(500 |Y+|=2 + 500 |Y+|=4) in {time.time() - t0:.1f}s -> {target_p}",
        flush=True,
    )
    return pkg


def build_or_load_2wiki_varcard_dev_bm25_top50(
    pkg: Optional[Dict[str, Any]] = None,
    bm25: Optional[FastSparseBM25] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Build or load cached `BM25(Q)` top-50 pools for `2wiki_varcard_dev` (`N=1,000`)."""
    from scry.data.v2_locks import assert_v2_locks

    bank_pkg = pkg if pkg is not None else load_2wiki_varcard_dev_open_corpus_bank()
    meta = list(bank_pkg["meta"])
    item_ids = [str(m["item_id"]) for m in meta]
    assert_v2_locks(item_ids, context="2wiki_varcard_dev_bm25_top50")

    bp: Sequence[str] = bank_pkg["bank_passages"]
    oc_dir = get_data_cache_dir("open_corpus")
    out_p = Path(cache_path) if cache_path is not None else (oc_dir / "2wiki_varcard_dev_bm25_top50.json")
    if out_p.exists() and not force:
        rec = json.loads(out_p.read_text(encoding="utf-8"))
        assert_v2_locks(rec.get("item_ids") or [], context="2wiki_varcard_dev_bm25_top50_cached")
        cached_bs = int(rec.get("bank_size", (rec.get("extra") or {}).get("bank_size", -1)))
        if list(rec.get("item_ids") or []) == item_ids and cached_bs == len(bp):
            return rec

    bm = bm25 if bm25 is not None else FastSparseBM25(bp, verbose=False)
    top50 = [bm.search_text_topk(str(m["question"]), k=50) for m in meta]

    by_type: Dict[str, Dict[str, float]] = {}
    for qt in ("comparison", "bridge_comparison"):
        c20, c50 = [], []
        for m, row in zip(meta, top50):
            if m["question_type"] != qt:
                continue
            g = [int(x) for x in m["gold_bank_indices"]]
            s20, s50 = set(row[:20]), set(row[:50])
            c20.append(int(all(x in s20 for x in g)))
            c50.append(int(all(x in s50 for x in g)))
        by_type[qt] = {
            "n": len(c20),
            "ceiling_top20_pct": round(100.0 * float(np.mean(c20)), 3) if c20 else 0.0,
            "ceiling_top50_pct": round(100.0 * float(np.mean(c50)), 3) if c50 else 0.0,
        }

    save_first_stage_cache(
        out_p,
        meta=meta,
        top50_ids=top50,
        retriever_name="bm25",
        extra={"bank_size": len(bp), "dataset": "2wiki_varcard_dev", "by_question_type": by_type},
    )
    return json.loads(out_p.read_text(encoding="utf-8"))


def load_musique_open_corpus_bank(
    cache_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build or load the `~102.0K`-passage unique `MuSiQue` train+val open-corpus bank (`100.0%` gold coverage).

    Stores ordered `gold_bank_indices` matching causal `question_decomposition` hop order (`H_1 .. H_m`),
    `n_hops`, and `v2_split` (`musique_dev_tune` vs `musique_dev_eval`) for all `2,417` `MuSiQue-dev` items.
    """
    from scry.data.v2_locks import (
        assert_v2_locks,
        get_musique_dev_eval_ids,
        get_musique_dev_tune_ids,
    )

    tune_set = set(get_musique_dev_tune_ids())
    eval_set = set(get_musique_dev_eval_ids())
    target_p = Path(cache_path) if cache_path is not None else (get_data_cache_dir("banks") / "musique_open_corpus_bank.pt")
    if target_p.exists():
        pkg = torch.load(target_p, map_location="cpu", weights_only=False)
        meta_ids = [str(m["item_id"]) for m in pkg["meta"]]
        assert_v2_locks(meta_ids, context=f"musique_open_corpus_bank_cached:{target_p}")
        if len(meta_ids) == 2417:
            return pkg

    from datasets import load_dataset

    t0 = time.time()
    ds_all = load_dataset("dgslibisey/MuSiQue")
    bank_passages: List[str] = []
    seen_exact: Dict[str, int] = {}

    def _add(t: str, txt: str) -> int:
        fp = format_passage(t, txt)
        if fp not in seen_exact:
            seen_exact[fp] = len(bank_passages)
            bank_passages.append(fp)
        return seen_exact[fp]

    meta: List[Dict[str, Any]] = []
    # 1. Index all MuSiQue validation paragraphs & construct dev metadata
    for row in ds_all["validation"]:
        if not row.get("answerable", True):
            continue
        iid = str(row["id"])
        paras = row.get("paragraphs") or []
        decomp = row.get("question_decomposition") or []
        n_hops = len(decomp)
        if n_hops < 2:
            continue

        pid_by_idx: Dict[int, int] = {}
        for p in paras:
            pid_by_idx[int(p["idx"])] = _add(str(p["title"]).strip(), str(p["paragraph_text"]).strip())

        gold_bank_indices: List[int] = []
        for step in decomp:
            p_sup = step.get("paragraph_support_idx")
            if p_sup is not None and int(p_sup) in pid_by_idx:
                gold_bank_indices.append(pid_by_idx[int(p_sup)])
        if len(gold_bank_indices) != n_hops:
            # Fallback to is_supporting order if any index missing
            gold_bank_indices = [pid_by_idx[int(p["idx"])] for p in paras if p.get("is_supporting")]

        ans = str(row["answer"]).strip()
        aliases = list(dict.fromkeys([ans] + [str(a).strip() for a in (row.get("answer_aliases") or []) if str(a).strip()]))
        v2_split = "musique_dev_tune" if iid in tune_set else ("musique_dev_eval" if iid in eval_set else "unknown")
        meta.append(
            {
                "item_id": iid,
                "v2_split": v2_split,
                "question": str(row["question"]).strip(),
                "answer": ans,
                "aliases": aliases,
                "answer_type": classify_answer_type(ans),
                "n_hops": int(n_hops),
                "gold_bank_indices": gold_bank_indices,
            }
        )

    val_bank_len = len(bank_passages)
    # 2. Index all unique MuSiQue train paragraphs into the open-corpus bank
    for row in ds_all["train"]:
        for p in row.get("paragraphs") or []:
            _add(str(p["title"]).strip(), str(p["paragraph_text"]).strip())

    assert_v2_locks([m["item_id"] for m in meta], context="musique_open_corpus_bank_build")
    if len(meta) != 2417:
        raise RuntimeError(f"Expected 2,417 MuSiQue-dev items, got {len(meta)}")

    pkg = {
        "meta": meta,
        "bank_passages": bank_passages,
        "val_bank_len": val_bank_len,
        "total_bank_len": len(bank_passages),
        "gold_coverage_pct": 100.0,
    }
    target_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(pkg, target_p)
    print(
        f"[MuSiQue Open-Corpus Bank] Built {len(bank_passages):,} unique passages for {len(meta)} dev items "
        f"in {time.time() - t0:.1f}s -> {target_p}",
        flush=True,
    )
    return pkg


def build_or_load_musique_bm25_top50(
    pkg: Optional[Dict[str, Any]] = None,
    bm25: Optional[FastSparseBM25] = None,
    cache_path: Optional[Path] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Build or load cached `BM25(Q)` top-50 pools for all `2,417` `MuSiQue-dev` items over the `~102K` bank."""
    from scry.data.v2_locks import assert_v2_locks

    bank_pkg = pkg if pkg is not None else load_musique_open_corpus_bank()
    meta = list(bank_pkg["meta"])
    item_ids = [str(m["item_id"]) for m in meta]
    assert_v2_locks(item_ids, context="musique_open_corpus_bm25_top50")

    oc_dir = get_data_cache_dir("open_corpus")
    out_p = Path(cache_path) if cache_path is not None else (oc_dir / "musique_dev_open_corpus_bm25_top50.json")
    if out_p.exists() and not force:
        rec = json.loads(out_p.read_text(encoding="utf-8"))
        assert_v2_locks(rec.get("item_ids") or [], context="musique_open_corpus_bm25_top50_cached")
        if list(rec.get("item_ids") or []) == item_ids:
            return rec

    bp: Sequence[str] = bank_pkg["bank_passages"]
    bm = bm25 if bm25 is not None else FastSparseBM25(bp, verbose=False)
    top50 = [bm.search_text_topk(str(m["question"]), k=50) for m in meta]
    save_first_stage_cache(
        out_p,
        meta=meta,
        top50_ids=top50,
        retriever_name="bm25",
        extra={"bank_size": len(bp), "dataset": "musique_dev_open_corpus"},
    )
    return json.loads(out_p.read_text(encoding="utf-8"))


class DenseBGEM3Retriever:
    """Unified dense `BAAI/bge-m3` retriever matching `FastSparseBM25`'s text-query interface.

    Caches encoded query vectors in RAM so repeated queries across rounds or arms cost zero GPU compute.
    """

    retriever_type = "bge_m3"

    def __init__(
        self,
        embeddings_path: Path,
        encoder: Any,
        device: Optional[str] = None,
        max_length: int = 256,
    ):
        self.index = DenseBGEM3Index(embeddings_path=embeddings_path, device=device)
        self.encoder = encoder
        self.max_length = int(max_length)
        self._q_cache: Dict[str, np.ndarray] = {}

    def _encode_query(self, query: str) -> np.ndarray:
        key = str(query).strip()
        vec = self._q_cache.get(key)
        if vec is None:
            vec = self.encoder.encode_texts([key], batch_size=1, max_length=self.max_length)[0]
            self._q_cache[key] = vec
        return vec

    def prewarm_queries(self, queries: Sequence[str], batch_size: int = 256) -> None:
        """Batch-encode all unique uncached query strings in ONE encoder call and cache them."""
        missing: List[str] = []
        seen: set[str] = set()
        for q in queries:
            key = str(q).strip()
            if key and key not in self._q_cache and key not in seen:
                seen.add(key)
                missing.append(key)
        if not missing:
            return
        vecs = self.encoder.encode_texts(missing, batch_size=int(batch_size), max_length=self.max_length)
        for key, vec in zip(missing, vecs):
            self._q_cache[key] = np.asarray(vec, dtype=np.float32)

    def search_text_topk(
        self,
        query: str,
        k: int = 20,
        exclude: Optional[Sequence[int]] = None,
    ) -> List[int]:
        q_str = str(query).strip()
        if not q_str:
            return []
        vec = self._encode_query(q_str)
        ex = [list(exclude)] if exclude else None
        ids_batch, _ = self.index.search_vectors_topk(vec[None, :], k=int(k), exclude=ex)
        return [int(x) for x in ids_batch[0]]

    def search_text_topk_batch(
        self,
        queries: Sequence[str],
        k: int = 20,
        excludes: Optional[Sequence[Optional[Sequence[int]]]] = None,
        chunk_size: int = 512,
        encode_batch_size: int = 256,
    ) -> List[List[int]]:
        """Batch-encode uncached queries and run chunked matrix-matrix `[chunk, 1024] @ [1024, N_bank]` search."""
        n = len(queries)
        if n == 0:
            return []
        out: List[List[int]] = [[] for _ in range(n)]
        active_pos: List[int] = []
        active_qs: List[str] = []
        for i, q in enumerate(queries):
            qs = str(q).strip()
            if qs:
                active_pos.append(i)
                active_qs.append(qs)
        if not active_qs:
            return out

        self.prewarm_queries(active_qs, batch_size=encode_batch_size)
        vecs_all = np.stack([self._q_cache[q] for q in active_qs], axis=0)
        cs = max(1, int(chunk_size))
        for st in range(0, len(active_pos), cs):
            ed = min(len(active_pos), st + cs)
            pos_chunk = active_pos[st:ed]
            vec_chunk = vecs_all[st:ed]
            if excludes is not None:
                ex_chunk = [list(excludes[p] or []) for p in pos_chunk]
            else:
                ex_chunk = None
            ids_batch, _ = self.index.search_vectors_topk(vec_chunk, k=int(k), exclude=ex_chunk)
            for p, ids_row in zip(pos_chunk, ids_batch):
                out[p] = [int(x) for x in ids_row]
        return out

    def search_weighted_terms(
        self,
        question: str,
        bridge_terms: Sequence[Tuple[str, float]],
        k: int = 20,
        exclude: Optional[Sequence[int]] = None,
        focused_only: bool = False,
        max_terms: int = 8,
    ) -> List[int]:
        if not bridge_terms:
            return []
        ordered = sorted(bridge_terms, key=lambda x: (-float(x[1]), str(x[0])))[:max_terms]
        added = " ".join(str(w).strip() for w, wt in ordered if str(w).strip() and float(wt) > 0.0).strip()
        if not added:
            return []
        q_str = added if focused_only else f"{question} {added}".strip()
        return self.search_text_topk(q_str, k=k, exclude=exclude)


def get_v2_bge_bank_paths(dataset_name: str) -> Tuple[Path, Path]:
    """Return canonical `(embeddings_fp16_npy, top50_json)` paths for each open-corpus bank."""
    oc_dir = get_data_cache_dir("open_corpus")
    if dataset_name in ("2wiki_dev", "2wiki_500_1500"):
        return oc_dir / "2wiki_dev_bank_bge_m3_fp16.npy", oc_dir / "2wiki_500_1500_bge_m3_top50.json"
    if dataset_name == "2wiki_varcard_dev":
        return oc_dir / "2wiki_varcard_dev_bank_bge_m3_fp16.npy", oc_dir / "2wiki_varcard_dev_bge_m3_top50.json"
    if dataset_name in ("musique", "musique_dev", "musique_dev_eval"):
        return oc_dir / "musique_dev_bank_bge_m3_fp16.npy", oc_dir / "musique_dev_open_corpus_bge_m3_top50.json"
    raise ValueError(f"Unknown open-corpus dataset for BGE-M3 bank: {dataset_name}")


def load_bge_top50_cache(
    dataset_name: str,
    expected_bank_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Load a cached `BGE-M3` first-stage `top-50` JSON, strictly enforcing `assert_v2_locks` & `bank_size`."""
    from scry.data.v2_locks import assert_v2_locks

    _, top50_p = get_v2_bge_bank_paths(dataset_name)
    if not top50_p.exists():
        raise FileNotFoundError(
            f"BGE-M3 top-50 cache not found at {top50_p}. Run `scripts/build_open_corpus_banks.py` on GPU first."
        )
    rec = json.loads(top50_p.read_text(encoding="utf-8"))
    assert_v2_locks(rec.get("item_ids") or [], context=f"bge_top50_cache:{dataset_name}")
    if expected_bank_size is not None:
        cached_bs = int(rec.get("bank_size", (rec.get("extra") or {}).get("bank_size", -1)))
        if cached_bs != int(expected_bank_size):
            raise RuntimeError(
                f"Stale BGE-M3 top-50 cache for {dataset_name}: cached bank_size={cached_bs} != expected={int(expected_bank_size)} ({top50_p})"
            )
    return rec
