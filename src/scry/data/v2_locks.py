"""Un-bypassable Scry V2 Triple Holdout Lock & Cryptographically Verified Dev/Sealed Split Manifest.

Pins exact counts and newline-joined SHA-256 digests for all Scry V2 splits:
  1. `musique_dev_tune` (`N = 1,208`: `626` 2h, `380` 3h, `202` 4h = `582` `3–4h`)
  2. `musique_dev_eval` (`N = 1,209`: `626` 2h, `380` 3h, `203` 4h = `583` `3–4h`)
  3. `2wiki_varcard_dev` (`N = 1,000`: `500` `comparison` `|Y+|=2` + `500` `bridge_comparison` `|Y+|=4`)
  4. `sealed_v2_2wiki_varcard` (`N = 3,000`: `1,500` `comparison` `|Y+|=2` + `1,500` `bridge_comparison` `|Y+|=4`)

Enforces the un-bypassable triple holdout lock across:
  - `sealed_v2_2wiki_varcard` (`N = 3,000`)
  - historical `reserve_half2` (`N = 2,643`, SHA-256 `764c8d83...`)
  - `SWE-bench_Verified \\ SWE-bench_Lite` (`N = 407`, SHA-256 `29fa3bfa...`)

ZERO bypass flags, environment variables, or unseal functions exist in this module.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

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

# Pinned immutable Scry V2 split counts & newline-joined SHA-256 digests.
EXPECTED_MUSIQUE_DEV_TUNE_COUNT = 1208
EXPECTED_MUSIQUE_DEV_TUNE_SHA256 = "c7356c3a9ae09bc53b8e0c5f511086c1cf7931e725d21b557b8a71c83041ca68"

EXPECTED_MUSIQUE_DEV_EVAL_COUNT = 1209
EXPECTED_MUSIQUE_DEV_EVAL_SHA256 = "d8e1fd0b721d826f30ff7601ae36231db3ec9359fb8a2236e4969936149ca473"

EXPECTED_2WIKI_VARCARD_DEV_COUNT = 1000
EXPECTED_2WIKI_VARCARD_DEV_SHA256 = "4e0c2bba17e7a614c99d510dcf8de2692f0dbc3118e58f7401289d28938f278d"

EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT = 3000
EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256 = "ebc2ae33b48c27a92b01d8fcc3080fe126efb640a6e3fd7b4f01a02423bf1553"

def _get_v2_split_manifest_path() -> Path:
    return resolve_split_manifest_path("v2_split_manifest.json")


class V2HoldoutLockError(RuntimeError):
    """Raised whenever code touches a sealed holdout item or tampers with the split manifest."""


def _verify_v2_manifest_dict(rec: Dict[str, Any], source_label: str = "") -> Dict[str, Any]:
    """Cryptographically verify counts, pinned SHA-256s, mutual disjointness, and 0 v1 2Wiki overlap."""
    ctx = f" [{source_label}]" if source_label else ""
    try:
        tune_ids = [str(x) for x in rec["musique_dev_tune_ids"]]
        eval_ids = [str(x) for x in rec["musique_dev_eval_ids"]]
        vc_dev_ids = [str(x) for x in rec["2wiki_varcard_dev_ids"]]
        vc_sealed_ids = [str(x) for x in rec["sealed_v2_2wiki_varcard_ids"]]
    except KeyError as exc:
        raise V2HoldoutLockError(f"Malformed V2 split manifest{ctx}: missing key {exc}") from exc

    checks = [
        ("musique_dev_tune", tune_ids, EXPECTED_MUSIQUE_DEV_TUNE_COUNT, EXPECTED_MUSIQUE_DEV_TUNE_SHA256),
        ("musique_dev_eval", eval_ids, EXPECTED_MUSIQUE_DEV_EVAL_COUNT, EXPECTED_MUSIQUE_DEV_EVAL_SHA256),
        ("2wiki_varcard_dev", vc_dev_ids, EXPECTED_2WIKI_VARCARD_DEV_COUNT, EXPECTED_2WIKI_VARCARD_DEV_SHA256),
        (
            "sealed_v2_2wiki_varcard",
            vc_sealed_ids,
            EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
            EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
        ),
    ]
    shas: Dict[str, str] = {}
    for name, ids, exp_n, exp_sha in checks:
        if len(ids) != exp_n:
            raise V2HoldoutLockError(f"{name} count mismatch{ctx}: expected {exp_n}, got {len(ids)}")
        if len(set(ids)) != len(ids):
            raise V2HoldoutLockError(f"{name} contains duplicate item IDs{ctx}")
        actual_sha = sha256_id_list(ids)
        if actual_sha != exp_sha:
            raise V2HoldoutLockError(f"{name} SHA-256 mismatch{ctx}: expected {exp_sha}, got {actual_sha}")
        shas[f"{name}_ids"] = actual_sha

    s_tune, s_eval = set(tune_ids), set(eval_ids)
    if s_tune & s_eval:
        raise V2HoldoutLockError(f"musique_dev_tune and musique_dev_eval overlap{ctx}: {len(s_tune & s_eval)}")

    s_vc_dev, s_vc_sealed = set(vc_dev_ids), set(vc_sealed_ids)
    if s_vc_dev & s_vc_sealed:
        raise V2HoldoutLockError(
            f"2wiki_varcard_dev and sealed_v2_2wiki_varcard overlap{ctx}: {len(s_vc_dev & s_vc_sealed)}"
        )

    # Verify ZERO overlap of all 4,000 V2 2Wiki varcard IDs against all 6,785 v1 2Wiki IDs.
    v1_m = load_split_manifest()
    v1_all = set(v1_m["dev_1500_ids"]) | set(v1_m["confirm_half1_ids"]) | set(v1_m["reserve_half2_ids"])
    v2_w2_all = s_vc_dev | s_vc_sealed
    v1_overlap = v2_w2_all & v1_all
    if v1_overlap:
        raise V2HoldoutLockError(
            f"V2 2Wiki varcard splits overlap v1 2Wiki IDs{ctx}: {len(v1_overlap)} IDs (sample={sorted(v1_overlap)[:5]})"
        )

    return {
        "manifest_path": source_label,
        "musique_dev_tune_ids": tuple(tune_ids),
        "musique_dev_eval_ids": tuple(eval_ids),
        "2wiki_varcard_dev_ids": tuple(vc_dev_ids),
        "sealed_v2_2wiki_varcard_ids": tuple(vc_sealed_ids),
        "musique_dev_tune_set": frozenset(tune_ids),
        "musique_dev_eval_set": frozenset(eval_ids),
        "2wiki_varcard_dev_set": frozenset(vc_dev_ids),
        "sealed_v2_2wiki_varcard_set": frozenset(vc_sealed_ids),
        "sha256": shas,
    }


@lru_cache(maxsize=1)
def load_v2_split_manifest() -> Dict[str, Any]:
    """Load and cryptographically verify `artifacts/splits/v2_split_manifest.json`."""
    mp = _get_v2_split_manifest_path()
    if not mp.is_file():
        raise V2HoldoutLockError(f"Missing committed V2 split manifest: {mp}")
    rec = json.loads(mp.read_text(encoding="utf-8"))
    return _verify_v2_manifest_dict(rec, source_label=str(mp))


def get_musique_dev_tune_ids() -> List[str]:
    """Return the verified ordered list of `musique_dev_tune` IDs (`N = 1,208`)."""
    return list(load_v2_split_manifest()["musique_dev_tune_ids"])


def get_musique_dev_eval_ids() -> List[str]:
    """Return the verified ordered list of `musique_dev_eval` IDs (`N = 1,209`)."""
    return list(load_v2_split_manifest()["musique_dev_eval_ids"])


def get_2wiki_varcard_dev_ids() -> List[str]:
    """Return the verified ordered list of `2wiki_varcard_dev` IDs (`N = 1,000`: `500` `|Y+|=2` + `500` `|Y+|=4`)."""
    return list(load_v2_split_manifest()["2wiki_varcard_dev_ids"])


def get_sealed_v2_2wiki_varcard_ids() -> frozenset[str]:
    """Return the cryptographically verified immutable frozenset of `sealed_v2_2wiki_varcard` IDs (`N = 3,000`)."""
    return load_v2_split_manifest()["sealed_v2_2wiki_varcard_set"]


def assert_no_sealed_v2_2wiki_varcard(item_ids: Iterable[Any], context: str = "") -> None:
    """Un-bypassable fail-closed assertion that ZERO `sealed_v2_2wiki_varcard` IDs (`N = 3,000`) appear."""
    locked = get_sealed_v2_2wiki_varcard_ids()
    hits = [str(x) for x in item_ids if str(x) in locked]
    if hits:
        ctx = f" [{context}]" if context else ""
        raise V2HoldoutLockError(
            f"SEALED V2 2WIKI VARCARD VIOLATION{ctx}: detected {len(hits)} `sealed_v2_2wiki_varcard` "
            f"ID(s) (SHA-256 {EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256[:16]}...): sample={hits[:5]}"
        )


def assert_v2_locks(item_ids: Iterable[Any], context: str = "") -> None:
    """Enforce ALL THREE un-bypassable sealed holdout locks simultaneously:
      1. `sealed_v2_2wiki_varcard` (`N = 3,000`, SHA-256 `ebc2ae33...`)
      2. historical `reserve_half2` (`N = 2,643`, SHA-256 `764c8d83...`)
      3. `SWE-bench_Verified \\ SWE-bench_Lite` (`N = 407`, SHA-256 `29fa3bfa...`)
    """
    id_list = [str(x) for x in item_ids]
    ctx = f" [{context}]" if context else ""

    assert_no_sealed_v2_2wiki_varcard(id_list, context=context)

    res_locked = get_reserve_half2_ids()
    res_hits = [x for x in id_list if x in res_locked]
    if res_hits:
        raise V2HoldoutLockError(
            f"SEALED RESERVE_HALF2 VIOLATION{ctx}: detected {len(res_hits)} `reserve_half2` "
            f"ID(s) (SHA-256 {EXPECTED_RESERVE_HALF2_SHA256[:16]}...): sample={res_hits[:5]}"
        )

    swe_locked = get_swe_sealed_ids()
    swe_hits = [x for x in id_list if x in swe_locked]
    if swe_hits:
        raise V2HoldoutLockError(
            f"SEALED SWE-BENCH VIOLATION{ctx}: detected {len(swe_hits)} `SWE-bench_Verified \\ SWE-bench_Lite` "
            f"ID(s) (SHA-256 {EXPECTED_SWE_SEALED_SHA256[:16]}...): sample={swe_hits[:5]}"
        )


def assert_pool_v2_locks(items: Sequence[Dict[str, Any]], context: str = "") -> None:
    """Enforce the triple V2 sealed holdout lock across a list of pool/meta item dicts."""
    ids: List[str] = []
    for it in items:
        if "item_id" in it and it["item_id"] is not None:
            ids.append(str(it["item_id"]))
        if "id" in it and it["id"] is not None:
            ids.append(str(it["id"]))
        meta = it.get("meta") or {}
        for mk in ("instance_id", "source_id", "item_id"):
            if mk in meta and meta[mk] is not None:
                ids.append(str(meta[mk]))
    assert_v2_locks(ids, context=context)


def get_v2_lock_hygiene_summary() -> Dict[str, Any]:
    """Return verified lock metadata dict for embedding in evaluation reports and JSONs."""
    m = load_v2_split_manifest()
    return {
        "musique_dev_tune_count": EXPECTED_MUSIQUE_DEV_TUNE_COUNT,
        "musique_dev_tune_sha256": m["sha256"]["musique_dev_tune_ids"],
        "musique_dev_eval_count": EXPECTED_MUSIQUE_DEV_EVAL_COUNT,
        "musique_dev_eval_sha256": m["sha256"]["musique_dev_eval_ids"],
        "2wiki_varcard_dev_count": EXPECTED_2WIKI_VARCARD_DEV_COUNT,
        "2wiki_varcard_dev_sha256": m["sha256"]["2wiki_varcard_dev_ids"],
        "sealed_v2_2wiki_varcard_count": EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
        "sealed_v2_2wiki_varcard_sha256": m["sha256"]["sealed_v2_2wiki_varcard_ids"],
        "sealed_v2_2wiki_varcard_hits": 0,
        "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
        "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
        "reserve_half2_hits": 0,
        "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
        "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
        "swe_verified_minus_lite_hits": 0,
    }
