"""Scry 2.1 four-holdout lock and verified split manifest.

Enforces zero overlap across all four sealed holdouts simultaneously:
  1. `v21_sealed_eval` (N = 4,702 query IDs across NQ, MS MARCO, FiQA, SCIDOCS,
     TREC-DL20, HotpotQA, and 2Wiki)
  2. `sealed_v2_2wiki_varcard` (N = 3,000, SHA-256 ebc2ae33...)
  3. `reserve_half2` (N = 2,643, SHA-256 764c8d83...)
  4. `SWE-bench_Verified \\ SWE-bench_Lite` (N = 407, SHA-256 29fa3bfa...)
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from scry.config import resolve_split_manifest_path
from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    get_swe_sealed_ids,
)
from scry.data.locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    get_reserve_half2_ids,
    load_split_manifest,
    sha256_id_list,
)
from scry.data.v2_locks import (
    EXPECTED_2WIKI_VARCARD_DEV_COUNT,
    EXPECTED_MUSIQUE_DEV_EVAL_COUNT,
    EXPECTED_MUSIQUE_DEV_TUNE_COUNT,
    EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
    EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
    assert_v2_locks,
    get_2wiki_varcard_dev_ids,
    get_musique_dev_eval_ids,
    get_musique_dev_tune_ids,
    get_sealed_v2_2wiki_varcard_ids,
    get_v2_lock_hygiene_summary,
)

V21_ONEHOP_DATASETS: Tuple[str, ...] = (
    "nq",
    "msmarco",
    "scifact",
    "trec_dl19",
    "fiqa",
    "scidocs",
    "trec_dl20",
)

EXPECTED_V21_SEALED_COUNTS: Dict[str, int] = {
    "nq_sealed_ids": 1000,
    "msmarco_sealed_ids": 1000,
    "fiqa_sealed_ids": 648,
    "scidocs_sealed_ids": 1000,
    "trec_dl20_sealed_ids": 54,
    "hotpotqa_sealed_ids": 500,
    "2wiki_sealed_ids": 500,
}
EXPECTED_V21_SEALED_TOTAL_COUNT = 4702
EXPECTED_V21_SEALED_EVAL_SHA256 = "facb403a23b48d534d896e1fc2ef9c1468489446161ef2f978e4ee026890c627"

EXPECTED_V21_MIXED_SEALED_COUNTS: Dict[str, int] = {
    "mixed_nq_sealed_ids": 550,
    "mixed_msmarco_sealed_ids": 550,
    "mixed_fiqa_sealed_ids": 400,
    "mixed_1h_4h_sealed_ids": 2500,
}

EXPECTED_V21_NONSEALED_COUNTS: Dict[str, int] = {
    "nq_tune_ids": 600,
    "nq_dev_ids": 1000,
    "mixed_nq_dev_ids": 500,
    "msmarco_tune_ids": 600,
    "msmarco_dev_ids": 1000,
    "mixed_msmarco_dev_ids": 500,
    "scifact_dev_ids": 300,
    "mixed_scifact_dev_ids": 200,
    "trec_dl19_dev_ids": 43,
    "musique_dev_tune_ids": EXPECTED_MUSIQUE_DEV_TUNE_COUNT,
    "musique_dev_eval_ids": EXPECTED_MUSIQUE_DEV_EVAL_COUNT,
    "mixed_musique_dev_ids": 500,
    "2wiki_varcard_dev_ids": EXPECTED_2WIKI_VARCARD_DEV_COUNT,
    "mixed_2wiki_dev_ids": 300,
    "v21_cal_fit_ids": 1926,
    "v21_cal_val_ids": 482,
    "mixed_1h_4h_dev_ids": 2000,
}


def get_v21_split_manifest_path() -> Path:
    return resolve_split_manifest_path("v21_split_manifest.json")


class V21HoldoutLockError(RuntimeError):
    """Raised when non-unseal code touches a sealed holdout item or tampers with the manifest."""


def namespace_v21_id(dataset: str, raw_qid: Any) -> str:
    """Apply `f'{dataset}:{raw_qid}'` namespacing for 1-hop datasets; leave multi-hop/SWE IDs native."""
    ds = str(dataset).strip().lower()
    rq = str(raw_qid).strip()
    if ds in V21_ONEHOP_DATASETS:
        prefix = f"{ds}:"
        return rq if rq.startswith(prefix) else f"{prefix}{rq}"
    return rq


def normalize_question_key(question: str) -> str:
    """Lowercase alphanumeric whitespace-normalized question key for cross-split disjointness checks."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", str(question).lower())).strip()


def normalize_paragraph_key(text: str) -> str:
    """Lowercase alphanumeric key for gold-paragraph overlap verification."""
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def _check_sha256_hex(val: Any, name: str, ctx: str) -> str:
    s = str(val)
    if len(s) != 64 or any(c not in "0123456789abcdef" for c in s):
        raise V21HoldoutLockError(f"Invalid 64-char SHA-256 digest for {name}{ctx}: {val!r}")
    return s


def _verify_v21_manifest_dict(rec: Mapping[str, Any], source_label: str = "") -> Dict[str, Any]:
    """Verify all v2.1 split counts, SHA-256 digests, subset invariants, and four-holdout disjointness."""
    ctx = f" [{source_label}]" if source_label else ""
    if "sha256" not in rec or not isinstance(rec["sha256"], Mapping):
        raise V21HoldoutLockError(f"Malformed v2.1 split manifest{ctx}: missing 'sha256' mapping")

    recorded_shas: Mapping[str, Any] = rec["sha256"]
    parsed: Dict[str, Tuple[str, ...]] = {}
    verified_shas: Dict[str, str] = {}

    all_expected: Dict[str, int] = {}
    all_expected.update(EXPECTED_V21_SEALED_COUNTS)
    all_expected.update(EXPECTED_V21_MIXED_SEALED_COUNTS)
    all_expected.update(EXPECTED_V21_NONSEALED_COUNTS)

    for key, exp_n in all_expected.items():
        if key not in rec:
            raise V21HoldoutLockError(f"Malformed v2.1 split manifest{ctx}: missing key {key!r}")
        ids = [str(x) for x in rec[key]]
        if len(ids) != exp_n:
            raise V21HoldoutLockError(f"{key} count mismatch{ctx}: expected {exp_n}, got {len(ids)}")
        if len(set(ids)) != len(ids):
            raise V21HoldoutLockError(f"{key} contains duplicate item IDs{ctx}")
        actual_sha = sha256_id_list(ids)
        if key not in recorded_shas:
            raise V21HoldoutLockError(f"Missing recorded sha256 for {key}{ctx}")
        exp_sha = _check_sha256_hex(recorded_shas[key], key, ctx)
        if actual_sha != exp_sha:
            raise V21HoldoutLockError(f"{key} SHA-256 mismatch{ctx}: expected {exp_sha}, got {actual_sha}")
        parsed[key] = tuple(ids)
        verified_shas[key] = actual_sha

    prefix_checks = [
        ("nq_sealed_ids", "nq:"),
        ("nq_tune_ids", "nq:"),
        ("nq_dev_ids", "nq:"),
        ("mixed_nq_dev_ids", "nq:"),
        ("mixed_nq_sealed_ids", "nq:"),
        ("msmarco_sealed_ids", "msmarco:"),
        ("msmarco_tune_ids", "msmarco:"),
        ("msmarco_dev_ids", "msmarco:"),
        ("mixed_msmarco_dev_ids", "msmarco:"),
        ("mixed_msmarco_sealed_ids", "msmarco:"),
        ("scifact_dev_ids", "scifact:"),
        ("mixed_scifact_dev_ids", "scifact:"),
        ("trec_dl19_dev_ids", "trec_dl19:"),
        ("fiqa_sealed_ids", "fiqa:"),
        ("mixed_fiqa_sealed_ids", "fiqa:"),
        ("scidocs_sealed_ids", "scidocs:"),
        ("trec_dl20_sealed_ids", "trec_dl20:"),
    ]
    for key, pref in prefix_checks:
        bad = [x for x in parsed[key] if not x.startswith(pref)]
        if bad:
            raise V21HoldoutLockError(f"{key} violates prefix {pref!r}{ctx}: sample={bad[:5]}")

    sealed_union_list: List[str] = []
    for sk in EXPECTED_V21_SEALED_COUNTS:
        sealed_union_list.extend(parsed[sk])
    if (
        len(sealed_union_list) != EXPECTED_V21_SEALED_TOTAL_COUNT
        or len(set(sealed_union_list)) != EXPECTED_V21_SEALED_TOTAL_COUNT
    ):
        raise V21HoldoutLockError(
            f"v21_sealed_eval union count mismatch{ctx}: expected {EXPECTED_V21_SEALED_TOTAL_COUNT} unique IDs, "
            f"got {len(set(sealed_union_list))} unique / {len(sealed_union_list)} total"
        )
    sealed_sha = sha256_id_list(sealed_union_list)
    if sealed_sha != EXPECTED_V21_SEALED_EVAL_SHA256:
        raise V21HoldoutLockError(
            f"v21_sealed_eval_ids SHA-256 mismatch{ctx}: expected {EXPECTED_V21_SEALED_EVAL_SHA256}, got {sealed_sha}"
        )
    if "v21_sealed_eval_ids" in recorded_shas:
        exp_sealed_sha = _check_sha256_hex(recorded_shas["v21_sealed_eval_ids"], "v21_sealed_eval_ids", ctx)
        if sealed_sha != exp_sealed_sha:
            raise V21HoldoutLockError(
                f"v21_sealed_eval_ids recorded SHA mismatch{ctx}: expected {exp_sealed_sha}, got {sealed_sha}"
            )
    verified_shas["v21_sealed_eval_ids"] = sealed_sha

    subset_checks = [
        ("mixed_nq_sealed_ids", "nq_sealed_ids"),
        ("mixed_msmarco_sealed_ids", "msmarco_sealed_ids"),
        ("mixed_fiqa_sealed_ids", "fiqa_sealed_ids"),
        ("mixed_nq_dev_ids", "nq_dev_ids"),
        ("mixed_msmarco_dev_ids", "msmarco_dev_ids"),
        ("mixed_scifact_dev_ids", "scifact_dev_ids"),
        ("mixed_musique_dev_ids", "musique_dev_eval_ids"),
        ("mixed_2wiki_dev_ids", "2wiki_varcard_dev_ids"),
    ]
    for sub_k, sup_k in subset_checks:
        if not set(parsed[sub_k]).issubset(set(parsed[sup_k])):
            raise V21HoldoutLockError(f"{sub_k} is not a subset of {sup_k}{ctx}")

    exp_mixed_sealed = (
        set(parsed["mixed_nq_sealed_ids"])
        | set(parsed["mixed_msmarco_sealed_ids"])
        | set(parsed["mixed_fiqa_sealed_ids"])
        | set(parsed["hotpotqa_sealed_ids"])
        | set(parsed["2wiki_sealed_ids"])
    )
    if set(parsed["mixed_1h_4h_sealed_ids"]) != exp_mixed_sealed:
        raise V21HoldoutLockError(f"mixed_1h_4h_sealed_ids composition mismatch{ctx}")

    exp_mixed_dev = (
        set(parsed["mixed_nq_dev_ids"])
        | set(parsed["mixed_msmarco_dev_ids"])
        | set(parsed["mixed_scifact_dev_ids"])
        | set(parsed["mixed_musique_dev_ids"])
        | set(parsed["mixed_2wiki_dev_ids"])
    )
    if set(parsed["mixed_1h_4h_dev_ids"]) != exp_mixed_dev:
        raise V21HoldoutLockError(f"mixed_1h_4h_dev_ids composition mismatch{ctx}")

    s_fit = set(parsed["v21_cal_fit_ids"])
    s_val = set(parsed["v21_cal_val_ids"])
    if s_fit & s_val:
        raise V21HoldoutLockError(f"v21_cal_fit_ids and v21_cal_val_ids overlap{ctx}: {len(s_fit & s_val)}")
    exp_cal_tune = (
        set(parsed["nq_tune_ids"]) | set(parsed["msmarco_tune_ids"]) | set(parsed["musique_dev_tune_ids"])
    )
    if (s_fit | s_val) != exp_cal_tune:
        raise V21HoldoutLockError(f"v21_cal_fit_ids | v21_cal_val_ids != v21_cal_tune{ctx}")

    if list(parsed["musique_dev_tune_ids"]) != get_musique_dev_tune_ids():
        raise V21HoldoutLockError(f"musique_dev_tune_ids mismatch vs v2_locks.py{ctx}")
    if list(parsed["musique_dev_eval_ids"]) != get_musique_dev_eval_ids():
        raise V21HoldoutLockError(f"musique_dev_eval_ids mismatch vs v2_locks.py{ctx}")
    if list(parsed["2wiki_varcard_dev_ids"]) != get_2wiki_varcard_dev_ids():
        raise V21HoldoutLockError(f"2wiki_varcard_dev_ids mismatch vs v2_locks.py{ctx}")

    s_sealed = frozenset(sealed_union_list)
    nonsealed_all: Set[str] = set()
    for nk in EXPECTED_V21_NONSEALED_COUNTS:
        nonsealed_all.update(parsed[nk])
    if nonsealed_all & s_sealed:
        raise V21HoldoutLockError(
            f"Non-sealed v2.1 split overlaps v21_sealed_eval{ctx}: {len(nonsealed_all & s_sealed)}"
        )

    pairwise_disjoint = [
        ("nq_tune_ids", "nq_dev_ids"),
        ("nq_tune_ids", "nq_sealed_ids"),
        ("nq_dev_ids", "nq_sealed_ids"),
        ("msmarco_tune_ids", "msmarco_dev_ids"),
        ("msmarco_tune_ids", "msmarco_sealed_ids"),
        ("msmarco_dev_ids", "msmarco_sealed_ids"),
        ("musique_dev_tune_ids", "musique_dev_eval_ids"),
        ("2wiki_varcard_dev_ids", "2wiki_sealed_ids"),
    ]
    for ka, kb in pairwise_disjoint:
        ov = set(parsed[ka]) & set(parsed[kb])
        if ov:
            raise V21HoldoutLockError(f"{ka} and {kb} overlap{ctx}: {len(ov)} IDs (sample={sorted(ov)[:5]})")

    v1_m = load_split_manifest()
    v1_all = set(v1_m["dev_1500_ids"]) | set(v1_m["confirm_half1_ids"]) | set(v1_m["reserve_half2_ids"])
    s_v2_sealed = set(get_sealed_v2_2wiki_varcard_ids())
    s_2w_sealed = set(parsed["2wiki_sealed_ids"])
    w2_ov = s_2w_sealed & (v1_all | set(parsed["2wiki_varcard_dev_ids"]) | s_v2_sealed)
    if w2_ov:
        raise V21HoldoutLockError(
            f"2wiki_sealed_ids overlaps v1/v2 2Wiki splits{ctx}: {len(w2_ov)} (sample={sorted(w2_ov)[:5]})"
        )

    res_set = set(get_reserve_half2_ids())
    swe_set = set(get_swe_sealed_ids())
    all_v21_ids = nonsealed_all | set(s_sealed)
    if all_v21_ids & s_v2_sealed:
        raise V21HoldoutLockError(f"v2.1 manifest overlaps sealed_v2_2wiki_varcard{ctx}")
    if all_v21_ids & res_set:
        raise V21HoldoutLockError(f"v2.1 manifest overlaps reserve_half2{ctx}")
    if all_v21_ids & swe_set:
        raise V21HoldoutLockError(f"v2.1 manifest overlaps SWE-bench_Verified \\ Lite{ctx}")

    out: Dict[str, Any] = {
        "manifest_path": source_label,
        "v21_sealed_eval_ids": tuple(sealed_union_list),
        "v21_sealed_eval_set": s_sealed,
        "sha256": verified_shas,
        "counts": dict(rec.get("counts") or {}),
    }
    out.update(parsed)
    return out


@lru_cache(maxsize=4)
def _load_v21_split_manifest_cached(resolved_path: str) -> Dict[str, Any]:
    p = Path(resolved_path)
    if not p.is_file():
        raise V21HoldoutLockError(f"Missing v2.1 split manifest: {p}")
    rec = json.loads(p.read_text(encoding="utf-8"))
    return _verify_v21_manifest_dict(rec, source_label=str(p))


def load_v21_split_manifest(manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """Load and verify `v21_split_manifest.json`."""
    p = Path(manifest_path) if manifest_path is not None else get_v21_split_manifest_path()
    return _load_v21_split_manifest_cached(str(p.resolve()))


def get_v21_sealed_eval_ids(manifest_path: Optional[Path] = None) -> frozenset[str]:
    """Return the immutable frozenset of all N = 4,702 locked `v21_sealed_eval` query IDs."""
    return load_v21_split_manifest(manifest_path)["v21_sealed_eval_set"]


def assert_no_v21_sealed_eval(
    item_ids: Iterable[Any],
    context: str = "",
    manifest_path: Optional[Path] = None,
) -> None:
    """Assert that no `v21_sealed_eval` IDs (N = 4,702) appear in `item_ids`."""
    locked = get_v21_sealed_eval_ids(manifest_path)
    hits = [str(x) for x in item_ids if str(x) in locked]
    if hits:
        ctx = f" [{context}]" if context else ""
        sha = load_v21_split_manifest(manifest_path)["sha256"]["v21_sealed_eval_ids"]
        raise V21HoldoutLockError(
            f"Sealed v2.1 eval violation{ctx}: detected {len(hits)} v21_sealed_eval "
            f"ID(s) (SHA-256 {sha[:16]}): sample={hits[:5]}"
        )


def assert_v21_locks(
    item_ids: Iterable[Any],
    context: str = "",
    manifest_path: Optional[Path] = None,
) -> None:
    """Enforce all four sealed holdout locks simultaneously."""
    id_list = [str(x) for x in item_ids]
    try:
        assert_v2_locks(id_list, context=context)
    except Exception as exc:
        raise V21HoldoutLockError(str(exc)) from exc
    assert_no_v21_sealed_eval(id_list, context=context, manifest_path=manifest_path)


def assert_pool_v21_locks(
    items: Sequence[Mapping[str, Any]],
    context: str = "",
    manifest_path: Optional[Path] = None,
) -> None:
    """Enforce the four-holdout lock across pool item dicts (checking both canonical and raw IDs)."""
    ids: List[str] = []
    for it in items:
        ds = str(it.get("dataset") or "").strip().lower()
        for k in ("item_id", "id", "qid"):
            if k in it and it[k] is not None:
                val = str(it[k])
                ids.append(val)
                if ds in V21_ONEHOP_DATASETS:
                    ids.append(namespace_v21_id(ds, val))
        meta = it.get("meta") or {}
        if isinstance(meta, Mapping):
            for mk in ("instance_id", "source_id", "item_id", "raw_qid"):
                if mk in meta and meta[mk] is not None:
                    val = str(meta[mk])
                    ids.append(val)
                    if ds in V21_ONEHOP_DATASETS:
                        ids.append(namespace_v21_id(ds, val))
    assert_v21_locks(ids, context=context, manifest_path=manifest_path)


def assert_disjoint_splits_and_questions(
    splits_by_name: Mapping[str, Sequence[Mapping[str, Any]]],
    context: str = "",
) -> None:
    """Assert mutual query-ID and normalized-question disjointness across all provided splits."""
    ctx = f" [{context}]" if context else ""
    names = list(splits_by_name.keys())
    id_sets: Dict[str, Set[str]] = {}
    q_sets: Dict[str, Set[str]] = {}
    for name, items in splits_by_name.items():
        ids: Set[str] = set()
        qs: Set[str] = set()
        for it in items:
            iid = str(it.get("item_id", it.get("qid", it.get("id", ""))))
            if iid:
                ids.add(iid)
            q = it.get("question")
            if q is not None:
                nq = normalize_question_key(str(q))
                if nq:
                    qs.add(nq)
        id_sets[name] = ids
        q_sets[name] = qs

    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            id_ov = id_sets[a] & id_sets[b]
            if id_ov:
                raise V21HoldoutLockError(
                    f"Split ID overlap between {a} and {b}{ctx}: {len(id_ov)} (sample={sorted(id_ov)[:5]})"
                )
            q_ov = q_sets[a] & q_sets[b]
            if q_ov:
                raise V21HoldoutLockError(
                    f"Normalized question overlap between {a} and {b}{ctx}: {len(q_ov)} (sample={sorted(q_ov)[:3]})"
                )


def _extract_gold_paragraph_keys(pools: Sequence[Mapping[str, Any]]) -> Set[str]:
    keys: Set[str] = set()
    for it in pools:
        cands = it.get("candidates") or []
        gold_idx = set(int(x) for x in (it.get("gold_indices") or []))
        for idx, c in enumerate(cands):
            is_g = bool(c.get("is_gold")) or (idx in gold_idx)
            if is_g:
                txt = c.get("formatted") or c.get("text") or ""
                nk = normalize_paragraph_key(str(txt))
                if nk:
                    keys.add(nk)
    return keys


def assert_zero_gold_paragraph_overlap(
    train_pools: Sequence[Mapping[str, Any]],
    eval_pools: Sequence[Mapping[str, Any]],
    context: str = "",
) -> None:
    """Assert zero normalized gold-paragraph overlap between training and evaluation pools."""
    ctx = f" [{context}]" if context else ""
    tr_keys = _extract_gold_paragraph_keys(train_pools)
    ev_keys = _extract_gold_paragraph_keys(eval_pools)
    ov = tr_keys & ev_keys
    if ov:
        raise V21HoldoutLockError(
            f"Gold paragraph overlap violation{ctx}: {len(ov)} shared normalized gold paragraph(s)"
        )


def get_v21_lock_hygiene_summary(manifest_path: Optional[Path] = None) -> Dict[str, Any]:
    """Return verified four-holdout lock metadata for embedding in reports and JSON outputs."""
    v2_hyg = get_v2_lock_hygiene_summary()
    m = load_v21_split_manifest(manifest_path)
    out = dict(v2_hyg)
    out.update(
        {
            "v21_sealed_eval_count": EXPECTED_V21_SEALED_TOTAL_COUNT,
            "v21_sealed_eval_sha256": m["sha256"]["v21_sealed_eval_ids"],
            "v21_sealed_eval_hits": 0,
            "v21_sealed_breakdown": {k: len(m[k]) for k in EXPECTED_V21_SEALED_COUNTS},
            "v21_sealed_sha256_by_dataset": {k: m["sha256"][k] for k in EXPECTED_V21_SEALED_COUNTS},
            "v21_cal_fit_count": len(m["v21_cal_fit_ids"]),
            "v21_cal_fit_sha256": m["sha256"]["v21_cal_fit_ids"],
            "v21_cal_val_count": len(m["v21_cal_val_ids"]),
            "v21_cal_val_sha256": m["sha256"]["v21_cal_val_ids"],
            "mixed_1h_4h_dev_count": len(m["mixed_1h_4h_dev_ids"]),
            "mixed_1h_4h_dev_sha256": m["sha256"]["mixed_1h_4h_dev_ids"],
            "mixed_1h_4h_sealed_count": len(m["mixed_1h_4h_sealed_ids"]),
            "mixed_1h_4h_sealed_sha256": m["sha256"]["mixed_1h_4h_sealed_ids"],
            "sealed_v2_2wiki_varcard_count": EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
            "sealed_v2_2wiki_varcard_sha256": EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
            "sealed_v2_2wiki_varcard_hits": 0,
            "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
            "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
            "reserve_half2_hits": 0,
            "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
            "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
            "swe_verified_minus_lite_hits": 0,
        }
    )
    return out
