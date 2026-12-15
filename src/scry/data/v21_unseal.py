"""Cryptographic pre-unseal verifier and sealed `v21_sealed_eval` (N = 4,702) pool builder.

Enforces four holdout locks before any sealed item can be materialized:
  1. `sealed_v2_2wiki_varcard` (N = 3,000), `reserve_half2` (N = 2,643), and
     `SWE-bench_Verified \\ SWE-bench_Lite` (N = 407) remain fail-closed (0 hits).
  2. `v21_sealed_eval` (N = 4,702, SHA-256 `facb403a...`) cannot be read until
     `verify_v21_unseal_lock()` verifies:
       - Clean git working tree (when `check_git_clean=True` on live unseal)
       - `V21_PRE_UNSEAL_MANIFEST.json` schema (`H1..H8` margins, no `candidates` keys)
       - 64-char SHA-256 digests of all 15 checkpoints (5 three-seed families), all
         26 locked calibration JSONs (hashed offline from packaged `artifacts/`),
         and sealed runner code (when `verify_runner_code_on_disk=True` or when
         `packaged_runner_code_sha256` is recorded in a freshly generated manifest)
       - All four split manifests
  3. `v21_unseal_receipt.json` is written only on live unseal (`write_receipt=True`).
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import subprocess
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

from scry.config import (
    get_calibration_dir,
    get_ckpt_dir,
    get_data_cache_dir,
    get_pre_unseal_dir,
    get_repo_root,
    get_v21_calibration_dir,
    get_v21_data_cache_dir,
    resolve_split_manifest_path,
    to_portable_path,
)
from scry.data.bm25 import FastSparseBM25, bm25_tokenize
from scry.data.code_locks import (
    EXPECTED_SWE_SEALED_COUNT,
    EXPECTED_SWE_SEALED_SHA256,
    load_swe_sealed_manifest,
)
from scry.data.locks import (
    EXPECTED_RESERVE_HALF2_COUNT,
    EXPECTED_RESERVE_HALF2_SHA256,
    load_split_manifest,
    sha256_id_list,
)
from scry.data.open_corpus import format_passage, norm_title
from scry.data.v2_locks import (
    EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
    EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
    assert_v2_locks,
    load_v2_split_manifest,
)
from scry.data.v21_locks import (
    EXPECTED_V21_SEALED_COUNTS,
    EXPECTED_V21_SEALED_TOTAL_COUNT,
    load_v21_split_manifest,
    normalize_paragraph_key,
    normalize_question_key,
)
from scry.data.v21_pools import (
    build_1hop_pool_item,
    build_denoised_1hop_suff0_pool,
    build_multihop_suff0_pool,
    load_dpr_nq_short_answers,
    parse_trec_qrels_txt,
    rerank_bm25_pools_with_bgem3,
    run_nq_global_bm25_top100,
)

REPO_ROOT = get_repo_root()
DEFAULT_V21_PRE_UNSEAL_MANIFEST = get_pre_unseal_dir() / "V21_PRE_UNSEAL_MANIFEST.json"
DEFAULT_V21_BUNDLED_UNSEAL_RECEIPT = get_pre_unseal_dir() / "v21_unseal_receipt.json"
DEFAULT_V21_UNSEAL_RECEIPT = Path("results/v21_unseal/v21_unseal_receipt.json")
DEFAULT_V21_SEALED_POOLS_CACHE = Path("results/v21_unseal/sealed_pools")

EXPECTED_V21_MANIFEST_SHA256 = "9fc1a4219c1fe7ee578690d4bb2a9ae3850d0f6de2840f9f245a13c8a52e16ce"
EXPECTED_V21_BUNDLED_RECEIPT_SHA256 = "01b48cb0023f6c091d67ce76c88ec11083ae17bdb5a0cbe564dd831bfeb794e8"
EXPECTED_V21_SEALED_EVAL_SHA256 = "facb403a23b48d534d896e1fc2ef9c1468489446161ef2f978e4ee026890c627"

REQUIRED_V21_RUNNER_CODE_PATHS: Tuple[str, ...] = (
    "scry/data/v21_unseal.py",
    "scripts/v21_unseal_eval.py",
    "scry/data/manifests/v21_split_manifest.json",
    "scry/eval/v21_calibration.py",
    "scry/data/v21_locks.py",
)

PACKAGED_V21_RUNNER_CODE_PATHS: Tuple[str, ...] = (
    "src/scry/data/v21_unseal.py",
    "scripts/run_v21_sealed_unseal.py",
    "artifacts/splits/v21_split_manifest.json",
    "src/scry/eval/v21_calibration.py",
    "src/scry/data/v21_locks.py",
)

REQUIRED_V21_CHECKPOINT_GROUPS: Tuple[str, ...] = (
    "scry_v21_4b_3seed",
    "scry_v21_08b_3seed",
    "scry_v2_4b_3seed",
    "scry_v2_08b_3seed",
    "scry_v1_4b_3seed",
)

REQUIRED_V21_EXTERNAL_ARMS: Tuple[str, ...] = (
    "bge_v2_m3",
    "jina_v3_5",
    "qwen3_reranker_4b",
    "qrranker_4b",
)

EXPECTED_H1_H8_IDS: Tuple[str, ...] = ("H1", "H2", "H3", "H4", "H5", "H6", "H7", "H8")


def get_default_v21_pre_unseal_manifest() -> Path:
    """Resolve `V21_PRE_UNSEAL_MANIFEST.json` dynamically from `SCRY_ARTIFACTS_DIR` / `artifacts/`."""
    return get_pre_unseal_dir() / "V21_PRE_UNSEAL_MANIFEST.json"


def get_default_v21_bundled_unseal_receipt() -> Path:
    """Resolve `v21_unseal_receipt.json` dynamically from `SCRY_ARTIFACTS_DIR` / `artifacts/`."""
    return get_pre_unseal_dir() / "v21_unseal_receipt.json"


class V21UnsealError(RuntimeError):
    """Raised whenever any Scry 2.1 pre-unseal lock, digest, git cleanliness, or split check fails."""


def sha256_file(path: Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise V21UnsealError(f"Required locked artifact missing: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any, compact: bool = False) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    if compact:
        tmp_p.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    else:
        tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_p, p)
    return p


def _resolve_repo_path(root: Path, raw_path: str) -> Path:
    p = Path(raw_path).expanduser()
    return p if p.is_absolute() else (root / p)


def _verify_hex64(val: Any, label: str) -> str:
    if not isinstance(val, str) or len(val) != 64 or any(c not in "0123456789abcdef" for c in val.lower()):
        raise V21UnsealError(f"Invalid or missing 64-char SHA-256 digest for {label}: {val!r}")
    return val.lower()


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _natural_id_sort_key(raw_id: str) -> Tuple[int, Any]:
    s = str(raw_id)
    return (0, int(s)) if s.isdigit() else (1, s)


def assert_permanent_v21_external_locks(item_ids: Iterable[Any], context: str = "") -> None:
    """Enforce zero hits across `sealed_v2_2wiki_varcard`, `reserve_half2`, and `SWE-bench_Verified \\ Lite`."""
    assert_v2_locks([str(x) for x in item_ids], context=context or "v21_unseal_permanent_3holdout_lock")


def _assert_no_candidates_key(obj: Any, path_prefix: str = "") -> None:
    if isinstance(obj, dict):
        if "candidates" in obj:
            raise V21UnsealError(
                f"Forbidden 'candidates' key found in V21_PRE_UNSEAL_MANIFEST at '{path_prefix or '<root>'}'"
            )
        for k, v in obj.items():
            _assert_no_candidates_key(v, f"{path_prefix}.{k}" if path_prefix else str(k))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_no_candidates_key(v, f"{path_prefix}[{idx}]")


def _is_allowed_v21_live_unseal_porcelain_line(
    raw_line: str,
    allowed_prefixes: Sequence[str] = ("results/v21_unseal",),
) -> bool:
    path_part = raw_line[3:] if (len(raw_line) > 3 and raw_line[2] == " ") else raw_line.strip()
    cand_paths = [p.strip().strip('"') for p in path_part.split(" -> ")]
    norm_prefixes = tuple(pref.strip("/") for pref in allowed_prefixes if pref and pref.strip("/"))
    return bool(cand_paths) and all(
        any(p == pref or p.startswith(pref + "/") for pref in norm_prefixes) for p in cand_paths
    )


def _check_git_clean(
    repo_root: Path,
    allowed_prefixes: Sequence[str] = ("results/v21_unseal",),
) -> str:
    """Assert `git status --porcelain == ''` outside allowed live-unseal output dirs and return HEAD SHA."""
    try:
        r_stat = subprocess.run(
            ["git", "status", "--porcelain", "-uall"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        dirty_lines = [
            ln
            for ln in r_stat.stdout.splitlines()
            if ln.strip() and not _is_allowed_v21_live_unseal_porcelain_line(ln, allowed_prefixes=allowed_prefixes)
        ]
        if dirty_lines:
            raise V21UnsealError(
                "Git working tree is not clean (`git status --porcelain != ''`):\n" + "\n".join(dirty_lines)
            )
        r_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
        )
        sha = r_sha.stdout.strip()
        if len(sha) != 40:
            raise V21UnsealError(f"Unexpected git HEAD SHA: {sha!r}")
        return sha
    except V21UnsealError:
        raise
    except Exception as exc:
        raise V21UnsealError(f"Git cleanliness check failed: {exc}") from exc


def resolve_packaged_v21_calibration_path(
    root: Path,
    raw_path: str,
    *,
    v21_cal_dir: Optional[Path] = None,
    v2_cal_dir: Optional[Path] = None,
    prefer_packaged: bool = False,
) -> Path:
    """Resolve a v2.1 manifest calibration JSON across local results/ or packaged `<artifacts>/calibration_v21/`."""
    raw_p = _resolve_repo_path(root, raw_path)
    raw_norm = str(raw_path).replace("\\", "/")

    if v21_cal_dir is not None:
        v21_base = Path(v21_cal_dir)
    elif root.resolve() == REPO_ROOT.resolve():
        v21_base = get_v21_calibration_dir()
    else:
        v21_base = root / "artifacts" / "calibration_v21"

    if v2_cal_dir is not None:
        v2_base = Path(v2_cal_dir)
    elif root.resolve() == REPO_ROOT.resolve():
        v2_base = get_calibration_dir()
    else:
        v2_base = root / "artifacts" / "calibration"

    pkg_p: Path
    if "results/v2_closure/" in raw_norm:
        rel_tail = raw_norm.split("results/v2_closure/", 1)[1]
        pkg_p = v2_base / rel_tail
    elif "results/v21_phase1/calibration/" in raw_norm:
        rel_tail = raw_norm.split("results/v21_phase1/calibration/", 1)[1]
        pkg_p = v21_base / rel_tail
    elif raw_norm.endswith("stage4_external_oof_kish_cal.json"):
        pkg_p = v21_base / "stage4_external_oof_kish_cal.json"
    elif re.search(r"stage3_4b_seed(\d+)/eval_step_\d+/calibration_profiles_3seed\.json$", raw_norm):
        s = re.search(r"stage3_4b_seed(\d+)/", raw_norm).group(1)  # type: ignore[union-attr]
        pkg_p = v21_base / f"scry_v21_4b_seed{s}" / "calibration_profiles_3seed.json"
    elif re.search(r"stage2_08b/screen_r\d+_seed(\d+)/eval_step_\d+/calibration_profiles_3seed\.json$", raw_norm):
        s = re.search(r"_seed(\d+)/", raw_norm).group(1)  # type: ignore[union-attr]
        pkg_p = v21_base / f"scry_v21_08b_seed{s}" / "calibration_profiles_3seed.json"
    elif re.search(r"stage4_replicates/(scry_v21_(?:4b|08b)_seed\d+)/eval_final/calibration_profiles_3seed\.json$", raw_norm):
        tag = re.search(r"stage4_replicates/(scry_v21_(?:4b|08b)_seed\d+)/", raw_norm).group(1)  # type: ignore[union-attr]
        pkg_p = v21_base / tag / "calibration_profiles_3seed.json"
    elif len(Path(raw_norm).parts) >= 2:
        pkg_p = v21_base / Path(raw_norm).parent.name / Path(raw_norm).name
    else:
        pkg_p = v21_base / Path(raw_norm).name

    if prefer_packaged:
        if pkg_p.is_file():
            return pkg_p
        if raw_p.is_file():
            return raw_p
        return pkg_p

    if raw_p.is_file():
        return raw_p
    return pkg_p


def resolve_packaged_v21_checkpoint_dir(
    root: Path,
    raw_path: str,
    *,
    ckpt_dir: Optional[Path | str] = None,
) -> Path:
    """Resolve a v2.1 manifest checkpoint directory across explicit `ckpt_dir`, `SCRY_CKPT_DIR`, or checkpoints/."""
    p = _resolve_repo_path(root, raw_path)
    if ckpt_dir is None and p.is_dir():
        return p

    raw_norm = str(raw_path).replace("\\", "/").strip("/")
    if ckpt_dir is not None:
        ckpt_base = _resolve_repo_path(root, str(ckpt_dir))
    elif os.environ.get("SCRY_CKPT_DIR"):
        ckpt_base = get_ckpt_dir()
    else:
        ckpt_base = root / "checkpoints"

    if raw_norm.startswith("checkpoints/"):
        return ckpt_base / raw_norm[len("checkpoints/") :]

    patterns = (
        (r"^results/v21_phase2/stage3_4b_seed(\d+)/ckpt_step_\d+/final$", "scry_v21_4b_seed_{s}/final"),
        (
            r"^results/v21_phase2/stage4_replicates/scry_v21_4b_seed(\d+)/ckpt_step_\d+/final$",
            "scry_v21_4b_seed_{s}/final",
        ),
        (
            r"^results/v21_phase2/stage2_08b/screen_r\d+_seed(\d+)/ckpt_step_\d+/final$",
            "scry_v21_0_8b_seed_{s}/final",
        ),
        (
            r"^results/v21_phase2/stage4_replicates/scry_v21_08b_seed(\d+)/ckpt_step_\d+/final$",
            "scry_v21_0_8b_seed_{s}/final",
        ),
        (r"^results/(?:v2_phase_b|v2_closure)/scry_v2_4b_seed(\d+)/final$", "scry_v2_4b_seed_{s}/final"),
        (r"^results/v2_phase_a/A4_seed(\d+)/final$", "scry_v2_0_8b_seed_{s}/final"),
        (r"^results/(?:v2_phase_b|v2_closure)/scry_v1_4b_seed(\d+)/final$", "scry_v1_4b_seed_{s}/final"),
    )
    for pat, tpl in patterns:
        m = re.match(pat, raw_norm)
        if m:
            return ckpt_base / tpl.format(s=m.group(1))
    return p


def _verify_h1_h8_schema(manifest: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate pre-registered `H1..H8` schema, comparators, and margins."""
    ch = manifest.get("confirmatory_hypotheses") or {}
    if int(ch.get("total_confirmatory_tests", -1)) != 8:
        raise V21UnsealError(
            f"Expected 8 confirmatory hypotheses (H1..H8), got {ch.get('total_confirmatory_tests')!r}"
        )
    hyps = ch.get("hypotheses") or []
    if len(hyps) != 8:
        raise V21UnsealError(f"Expected 8 hypothesis entries in manifest, found {len(hyps)}")
    by_id = {str(h.get("id")): h for h in hyps}
    if tuple(str(h.get("id")) for h in hyps) != EXPECTED_H1_H8_IDS:
        raise V21UnsealError(f"Hypothesis IDs mismatch: expected {EXPECTED_H1_H8_IDS}, got {tuple(by_id.keys())}")

    def _req_float(h_id: str, key: str, expected: float) -> None:
        val = by_id[h_id].get(key)
        if val is None or abs(float(val) - expected) > 1e-9:
            raise V21UnsealError(f"{h_id}.{key} mismatch: expected {expected}, got {val!r}")

    def _req_list(h_id: str, key: str, expected: Sequence[str]) -> None:
        val = list(by_id[h_id].get(key) or [])
        if val != list(expected):
            raise V21UnsealError(f"{h_id}.{key} mismatch: expected {list(expected)}, got {val!r}")

    _req_float("H1", "margin_pp", -2.5)
    _req_list("H1", "comparators", ["qwen3_reranker_4b", "jina_v3_5"])
    _req_float("H2", "margin_pp", -3.0)
    _req_list("H2", "comparators", ["qwen3_reranker_4b", "jina_v3_5"])
    _req_float("H3", "margin_pp", -3.0)
    _req_list("H3", "strata", ["fiqa_sealed_d50", "scidocs_sealed_d50"])
    if by_id["H3"].get("comparator") != "qwen3_reranker_4b":
        raise V21UnsealError(f"H3.comparator mismatch: {by_id['H3'].get('comparator')!r}")
    _req_float("H4", "singleton_top1_ratio_min", 0.85)
    _req_float("H4", "max_mean_k_1h", 1.30)
    if by_id["H4"].get("comparator") != "head1c_cal":
        raise V21UnsealError(f"H4.comparator mismatch: {by_id['H4'].get('comparator')!r}")
    if by_id["H5"].get("comparator") != "qwen3_reranker_4b":
        raise V21UnsealError(f"H5.comparator mismatch: {by_id['H5'].get('comparator')!r}")
    _req_list("H6", "comparators", ["jina_v3_5", "qrranker_4b", "scry_v1_4b"])
    _req_list("H7", "comparators", ["qwen3_reranker_4b", "jina_v3_5"])
    _req_float("H7", "oof_kish_lcb_min", 0.90)
    _req_float("H8", "f2_cr_margin_pp", -1.5)
    _req_float("H8", "f1_ex_margin_pp", -2.5)
    if by_id["H8"].get("comparator") != "scry_v2_4b_default":
        raise V21UnsealError(f"H8.comparator mismatch: {by_id['H8'].get('comparator')!r}")

    return dict(ch)


def verify_v21_unseal_lock(
    manifest_path: Optional[Path | str] = None,
    repo_root: Optional[Path] = None,
    check_git_clean: bool = True,
    write_receipt: bool = False,
    receipt_path: Optional[Path] = None,
    verify_checkpoints_on_disk: bool = True,
    verify_runner_code_on_disk: bool = False,
    live_out_dir: Optional[Path | str] = None,
    ckpt_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Verify `V21_PRE_UNSEAL_MANIFEST.json`, all 15 checkpoint entries, 26 calibrations, and 4 splits.

    When `verify_checkpoints_on_disk=False` (CPU offline audit mode), all 26 locked calibration JSONs
    and all 4 split manifests are still hashed directly on disk, while checkpoint weight digests are
    validated as well-formed 64-char SHA-256 hex strings ready for verification after download.
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    eff_manifest = manifest_path if manifest_path is not None else get_default_v21_pre_unseal_manifest()
    mp = _resolve_repo_path(root, str(eff_manifest))
    if not mp.is_file():
        raise V21UnsealError(f"V21_PRE_UNSEAL_MANIFEST.json not found: {mp}")

    manifest_sha = sha256_file(mp)
    manifest = json.loads(mp.read_text(encoding="utf-8"))

    _assert_no_candidates_key(manifest)
    if manifest.get("status") != "V21_PRE_UNSEAL_FROZEN_SINGLE_OPERATING_POINT_LOCK":
        raise V21UnsealError(f"Unexpected v2.1 manifest status: {manifest.get('status')!r}")
    hyps_block = _verify_h1_h8_schema(manifest)

    allowed_git_prefixes: List[str] = ["results/v21_unseal"]
    for cand_dir in (
        _resolve_repo_path(root, str(live_out_dir)).resolve() if live_out_dir is not None else None,
        _resolve_repo_path(root, str(receipt_path)).resolve().parent if receipt_path is not None else None,
    ):
        if cand_dir is not None and cand_dir != root:
            try:
                rel_pref = cand_dir.relative_to(root).as_posix()
                if rel_pref and rel_pref not in allowed_git_prefixes:
                    allowed_git_prefixes.append(rel_pref)
            except ValueError:
                pass
    git_head_sha = _check_git_clean(root, allowed_prefixes=allowed_git_prefixes) if check_git_clean else None

    runner_shas_expected_raw = manifest.get("sealed_runner_code_sha256") or {}
    pkg_runner_shas_expected_raw = manifest.get("packaged_runner_code_sha256") or {}
    runner_shas_expected: Dict[str, str] = {}
    runner_shas_actual: Optional[Dict[str, str]] = {} if verify_runner_code_on_disk else None

    if pkg_runner_shas_expected_raw:
        for rel_pkg in PACKAGED_V21_RUNNER_CODE_PATHS:
            exp_sha = _verify_hex64(
                pkg_runner_shas_expected_raw.get(rel_pkg),
                f"packaged_runner_code_sha256[{rel_pkg}]",
            )
            act_sha = sha256_file(root / rel_pkg)
            if act_sha != exp_sha:
                raise V21UnsealError(
                    f"Packaged runner code SHA-256 mismatch for {rel_pkg}: expected {exp_sha}, got {act_sha}"
                )
            runner_shas_expected[rel_pkg] = exp_sha
    else:
        for rel_code in REQUIRED_V21_RUNNER_CODE_PATHS:
            exp_sha = _verify_hex64(runner_shas_expected_raw.get(rel_code), f"sealed_runner_code_sha256[{rel_code}]")
            runner_shas_expected[rel_code] = exp_sha
            if rel_code == "scry/data/manifests/v21_split_manifest.json":
                act_split_sha = sha256_file(resolve_split_manifest_path("v21_split_manifest.json"))
                if act_split_sha != exp_sha:
                    raise V21UnsealError(
                        f"v21_split_manifest.json SHA-256 mismatch: expected {exp_sha}, got {act_split_sha}"
                    )
            if verify_runner_code_on_disk:
                act_sha = sha256_file(root / rel_code)
                if act_sha != exp_sha:
                    raise V21UnsealError(
                        f"Sealed runner code SHA-256 mismatch for {rel_code}: expected {exp_sha}, got {act_sha}"
                    )
                assert runner_shas_actual is not None
                runner_shas_actual[rel_code] = act_sha

    sibling_v21_cal_dir = mp.parent.parent / "calibration_v21"
    sibling_v2_cal_dir = mp.parent.parent / "calibration"
    is_packaged_manifest = mp.parent.name == "pre_unseal" and sibling_v21_cal_dir.is_dir()
    v21_cal_override: Optional[Path] = sibling_v21_cal_dir if is_packaged_manifest else None
    v2_cal_override: Optional[Path] = sibling_v2_cal_dir if (is_packaged_manifest and sibling_v2_cal_dir.is_dir()) else None

    ckpts_block = manifest.get("checkpoints") or {}
    n_ckpts_verified = 0
    n_cal_files_hashed = 0

    def _verify_cal_pair(ent: Mapping[str, Any], path_k: str, sha_k: str, lbl: str, required: bool) -> None:
        nonlocal n_cal_files_hashed
        p_raw = ent.get(path_k)
        s_raw = ent.get(sha_k)
        if required and (not p_raw or not s_raw):
            raise V21UnsealError(f"Missing required {path_k}/{sha_k} for {lbl}")
        if p_raw is not None or s_raw is not None:
            if not p_raw or not s_raw:
                raise V21UnsealError(f"Incomplete file/hash entry ({path_k}, {sha_k}) for {lbl}")
            exp_c = _verify_hex64(s_raw, f"{lbl}:{sha_k}")
            cp = resolve_packaged_v21_calibration_path(
                root,
                str(p_raw),
                v21_cal_dir=v21_cal_override,
                v2_cal_dir=v2_cal_override,
                prefer_packaged=is_packaged_manifest,
            )
            act_c = sha256_file(cp)
            if act_c != exp_c:
                raise V21UnsealError(
                    f"Calibration SHA-256 mismatch for {lbl} ({p_raw} -> {cp}): expected {exp_c}, got {act_c}"
                )
            n_cal_files_hashed += 1

    for grp in REQUIRED_V21_CHECKPOINT_GROUPS:
        entries = ckpts_block.get(grp) or []
        if len(entries) != 3:
            raise V21UnsealError(f"Expected 3 seeds in manifest checkpoints['{grp}'], found {len(entries)}")
        is_v1 = grp == "scry_v1_4b_3seed"
        is_v2_4b = grp == "scry_v2_4b_3seed"
        for ent in entries:
            lbl = str(ent.get("label", "<unknown>"))
            ckpt_rel = ent.get("checkpoint_dir")
            if not ckpt_rel:
                raise V21UnsealError(f"Missing checkpoint_dir for {lbl}")
            resolved_cdir = resolve_packaged_v21_checkpoint_dir(root, str(ckpt_rel), ckpt_dir=ckpt_dir)

            sf_map = ent.get("backbone_safetensors_sha256") or {}
            if not sf_map:
                raise V21UnsealError(f"Missing backbone_safetensors_sha256 for {lbl}")
            for fname, exp_sha_raw in sf_map.items():
                exp_sha = _verify_hex64(exp_sha_raw, f"{lbl}:backbone/{fname}")
                if verify_checkpoints_on_disk:
                    bb_dir = resolved_cdir / "backbone" if (resolved_cdir / "backbone").is_dir() else resolved_cdir
                    act_sha = sha256_file(bb_dir / fname)
                    if act_sha != exp_sha:
                        raise V21UnsealError(
                            f"Backbone safetensors SHA-256 mismatch for {lbl} ({fname}): expected {exp_sha}, got {act_sha}"
                        )

            heads_exp = _verify_hex64(ent.get("scry_heads_pt_sha256"), f"{lbl}:scry_heads.pt")
            if verify_checkpoints_on_disk:
                heads_act = sha256_file(resolved_cdir / "scry_heads.pt")
                if heads_act != heads_exp:
                    raise V21UnsealError(
                        f"scry_heads.pt SHA-256 mismatch for {lbl}: expected {heads_exp}, got {heads_act}"
                    )

            if not is_v1:
                sh_exp = _verify_hex64(ent.get("scry_set_head_pt_sha256"), f"{lbl}:scry_set_head.pt")
                if verify_checkpoints_on_disk:
                    sh_act = sha256_file(resolved_cdir / "scry_set_head.pt")
                    if sh_act != sh_exp:
                        raise V21UnsealError(
                            f"scry_set_head.pt SHA-256 mismatch for {lbl}: expected {sh_exp}, got {sh_act}"
                        )
            elif ent.get("scry_set_head_pt_sha256") is not None:
                raise V21UnsealError(f"scry_v1_4b entry {lbl} should have scry_set_head_pt_sha256 == None")

            _verify_cal_pair(ent, "calibration_json_path", "calibration_json_sha256", lbl, required=True)
            if is_v2_4b:
                _verify_cal_pair(ent, "v2_default_tune_cal_path", "v2_default_tune_cal_sha256", lbl, required=True)
                _verify_cal_pair(
                    ent, "v2_default_closure_cal_d20_path", "v2_default_closure_cal_d20_sha256", lbl, required=True
                )
            n_ckpts_verified += 1

    ext_block = manifest.get("external_calibrations") or {}
    _verify_cal_pair(
        ext_block,
        "stage4_external_oof_kish_cal_path",
        "stage4_external_oof_kish_cal_sha256",
        "external:stage4_oof_kish",
        required=True,
    )
    ext_arms_map = ext_block.get("phase1_affine_sigmoid_cal") or {}
    for ea in REQUIRED_V21_EXTERNAL_ARMS:
        ent = ext_arms_map.get(ea) or {}
        _verify_cal_pair(ent, "path", "sha256", f"external:{ea}", required=True)

    v21_m = load_v21_split_manifest()
    sealed_union: List[str] = []
    for sk in EXPECTED_V21_SEALED_COUNTS:
        sealed_union.extend(v21_m[sk])
    actual_v21_sealed_sha = sha256_id_list(sealed_union)
    if (
        len(sealed_union) != EXPECTED_V21_SEALED_TOTAL_COUNT
        or actual_v21_sealed_sha != EXPECTED_V21_SEALED_EVAL_SHA256
    ):
        raise V21UnsealError(
            f"v21_sealed_eval manifest count/SHA mismatch: N={len(sealed_union)}, sha={actual_v21_sealed_sha}"
        )
    splits_block = manifest.get("split_manifests") or {}
    if int(splits_block.get("v21_sealed_eval_count", -1)) != EXPECTED_V21_SEALED_TOTAL_COUNT:
        raise V21UnsealError(
            f"Manifest v21_sealed_eval_count mismatch: {splits_block.get('v21_sealed_eval_count')!r}"
        )
    if splits_block.get("v21_sealed_eval_sha256") != EXPECTED_V21_SEALED_EVAL_SHA256:
        raise V21UnsealError(
            f"Manifest v21_sealed_eval_sha256 mismatch: {splits_block.get('v21_sealed_eval_sha256')!r}"
        )
    per_ds_expected = splits_block.get("v21_sealed_sha256_by_dataset") or {}
    for sk in EXPECTED_V21_SEALED_COUNTS:
        if per_ds_expected.get(sk) != v21_m["sha256"][sk]:
            raise V21UnsealError(f"Manifest per-dataset sealed SHA mismatch for {sk}")

    assert_permanent_v21_external_locks(sealed_union, context="verify_v21_unseal_lock:v21_sealed_eval_ids")

    v2_m = load_v2_split_manifest()
    if (
        len(v2_m["sealed_v2_2wiki_varcard_ids"]) != EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT
        or v2_m["sha256"]["sealed_v2_2wiki_varcard_ids"] != EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256
    ):
        raise V21UnsealError("sealed_v2_2wiki_varcard permanent lock verification failed")

    v1_m = load_split_manifest()
    if (
        len(v1_m["reserve_half2_ids"]) != EXPECTED_RESERVE_HALF2_COUNT
        or v1_m["sha256"]["reserve_half2_ids"] != EXPECTED_RESERVE_HALF2_SHA256
    ):
        raise V21UnsealError("reserve_half2 permanent lock verification failed")

    swe_m = load_swe_sealed_manifest()
    if (
        int(swe_m["swe_sealed_count"]) != EXPECTED_SWE_SEALED_COUNT
        or str(swe_m["swe_sealed_sha256"]) != EXPECTED_SWE_SEALED_SHA256
    ):
        raise V21UnsealError("SWE-bench_Verified \\ Lite permanent lock verification failed")

    receipt: Dict[str, Any] = {
        "stage": "v21_sealed_eval",
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_clean_checked": bool(check_git_clean),
        "git_head_sha": git_head_sha,
        "manifest_path": to_portable_path(mp, root=root),
        "manifest_sha256": manifest_sha,
        "checkpoints_verified_on_disk": bool(verify_checkpoints_on_disk),
        "runner_code_verified_on_disk": bool(verify_runner_code_on_disk or bool(pkg_runner_shas_expected_raw)),
        "sealed_runner_code_sha256": runner_shas_actual,
        "sealed_runner_code_sha256_expected": runner_shas_expected,
        "n_checkpoints_verified": n_ckpts_verified,
        "n_calibration_files_hashed": n_cal_files_hashed,
        "n_external_calibrations_verified": len(REQUIRED_V21_EXTERNAL_ARMS),
        "confirmatory_hypotheses_count": len(hyps_block["hypotheses"]),
        "v21_sealed_eval_count": EXPECTED_V21_SEALED_TOTAL_COUNT,
        "v21_sealed_eval_sha256": EXPECTED_V21_SEALED_EVAL_SHA256,
        "v21_sealed_sha256_by_dataset": {sk: v21_m["sha256"][sk] for sk in EXPECTED_V21_SEALED_COUNTS},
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
    if write_receipt:
        rec_p = (
            _resolve_repo_path(root, str(receipt_path)).resolve()
            if receipt_path is not None
            else (root / DEFAULT_V21_UNSEAL_RECEIPT).resolve()
        )
        receipt["receipt_file_path"] = to_portable_path(rec_p, root=root)
        if not rec_p.exists():
            _atomic_write_json(rec_p, receipt)
    return receipt


def build_v21_pre_unseal_manifest(
    out_path: Path | str,
    *,
    ckpt_dir: Optional[Path | str] = None,
    v21_cal_dir: Path | str = Path("results/v21_closure/calibration"),
    v2_closure_dir: Path | str = Path("results/v2_closure"),
    repo_root: Optional[Path] = None,
    template_manifest_path: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Build and self-verify a freshly locked `V21_PRE_UNSEAL_MANIFEST.json` for retrained checkpoints.

    Preserves the locked training recipe, statistical protocol, and 8 confirmatory hypotheses (`H1..H8`)
    from `template_manifest_path` while hashing all 15 checkpoints under `ckpt_dir`, all 26 calibration
    JSONs (under `v21_cal_dir` / `v2_closure_dir`, falling back to bundled `artifacts/calibration*`),
    `PACKAGED_V21_RUNNER_CODE_PATHS`, and all four holdout split manifests (`0` sealed touches).
    """
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    eff_tpl = template_manifest_path if template_manifest_path is not None else get_default_v21_pre_unseal_manifest()
    tpl_p = _resolve_repo_path(root, str(eff_tpl))
    if not tpl_p.is_file():
        raise V21UnsealError(f"Template v2.1 pre-unseal manifest not found: {tpl_p}")
    tpl = json.loads(tpl_p.read_text(encoding="utf-8"))

    if ckpt_dir is not None:
        ckpt_base = _resolve_repo_path(root, str(ckpt_dir))
    elif root == REPO_ROOT:
        ckpt_base = get_ckpt_dir()
    else:
        ckpt_base = root / "checkpoints"
    cal_base = _resolve_repo_path(root, str(v21_cal_dir))
    v2_cal_base = _resolve_repo_path(root, str(v2_closure_dir))

    def _locate_ckpt_dir(candidates: Sequence[str], label: str) -> Path:
        for sub in candidates:
            c = ckpt_base / sub
            if (c / "scry_heads.pt").is_file():
                return c
            if (c / "final" / "scry_heads.pt").is_file():
                return c / "final"
        raise V21UnsealError(f"Checkpoint dir missing for {label} under {ckpt_base} (tried {list(candidates)})")

    def _locate_cal_file(candidates: Sequence[Path], fallback_raw: str, label: str) -> Path:
        for cp in candidates:
            if cp.is_file():
                return cp
        pkg = resolve_packaged_v21_calibration_path(root, fallback_raw, prefer_packaged=True)
        if pkg.is_file():
            return pkg
        raise V21UnsealError(f"Calibration file missing for {label} (tried {[str(x) for x in candidates]} and {pkg})")

    def _hash_entry(
        *,
        label: str,
        seed: int,
        ckpt_candidates: Sequence[str],
        cal_candidates: Sequence[Path],
        fallback_cal_raw: str,
        has_set_head: bool,
        bs_d20: int,
        bs_d50: int,
        v2_cal_tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        cdir = _locate_ckpt_dir(ckpt_candidates, label)
        bb_dir = cdir / "backbone" if (cdir / "backbone").is_dir() else cdir
        sf_files = sorted(bb_dir.glob("*.safetensors"))
        if not sf_files:
            raise V21UnsealError(f"No .safetensors files found under {bb_dir} for {label}")
        cp = _locate_cal_file([*cal_candidates, cdir / "calibration_profiles.json"], fallback_cal_raw, label)
        ent: Dict[str, Any] = {
            "label": label,
            "seed": int(seed),
            "checkpoint_dir": to_portable_path(cdir, root=root),
            "backbone_safetensors_sha256": {p.name: sha256_file(p) for p in sf_files},
            "scry_heads_pt_sha256": sha256_file(cdir / "scry_heads.pt"),
            "scry_set_head_pt_sha256": sha256_file(cdir / "scry_set_head.pt") if has_set_head else None,
            "calibration_json_path": to_portable_path(cp, root=root),
            "calibration_json_sha256": sha256_file(cp),
            "bs_d20": int(bs_d20),
            "bs_d50": int(bs_d50),
        }
        if v2_cal_tag is not None:
            tc_p = _locate_cal_file(
                [v2_cal_base / v2_cal_tag / "tune_calibration.json"],
                f"results/v2_closure/{v2_cal_tag}/tune_calibration.json",
                f"{label}:tune_calibration",
            )
            cc_p = _locate_cal_file(
                [v2_cal_base / v2_cal_tag / "closure_tune_cal_d20.json"],
                f"results/v2_closure/{v2_cal_tag}/closure_tune_cal_d20.json",
                f"{label}:closure_tune_cal_d20",
            )
            ent["v2_default_tune_cal_path"] = to_portable_path(tc_p, root=root)
            ent["v2_default_tune_cal_sha256"] = sha256_file(tc_p)
            ent["v2_default_closure_cal_d20_path"] = to_portable_path(cc_p, root=root)
            ent["v2_default_closure_cal_d20_sha256"] = sha256_file(cc_p)
        return ent

    ckpts_out: Dict[str, List[Dict[str, Any]]] = {
        "scry_v21_4b_3seed": [
            _hash_entry(
                label=f"scry_v21_4b_seed{s}",
                seed=s,
                ckpt_candidates=(f"scry_v21_4b_seed{s}", f"scry_v21_4b_seed_{s}"),
                cal_candidates=(
                    cal_base / f"scry_v21_4b_seed{s}" / "calibration_profiles_3seed.json",
                    cal_base / f"scry_v21_4b_seed{s}" / "calibration_profiles.json",
                ),
                fallback_cal_raw=f"results/v21_phase2/stage4_replicates/scry_v21_4b_seed{s}/eval_final/calibration_profiles_3seed.json",
                has_set_head=True,
                bs_d20=16,
                bs_d50=8,
            )
            for s in (42, 43, 44)
        ],
        "scry_v21_08b_3seed": [
            _hash_entry(
                label=f"scry_v21_08b_seed{s}",
                seed=s,
                ckpt_candidates=(f"scry_v21_08b_seed{s}", f"scry_v21_0_8b_seed_{s}", f"scry_v21_08b_seed_{s}"),
                cal_candidates=(
                    cal_base / f"scry_v21_08b_seed{s}" / "calibration_profiles_3seed.json",
                    cal_base / f"scry_v21_08b_seed{s}" / "calibration_profiles.json",
                ),
                fallback_cal_raw=f"results/v21_phase2/stage4_replicates/scry_v21_08b_seed{s}/eval_final/calibration_profiles_3seed.json",
                has_set_head=True,
                bs_d20=32,
                bs_d50=16,
            )
            for s in (42, 43, 44)
        ],
        "scry_v2_4b_3seed": [
            _hash_entry(
                label=f"scry_v2_4b_seed{s}",
                seed=s,
                ckpt_candidates=(f"scry_v2_4b_seed_{s}", f"scry_v2_4b_seed{s}"),
                cal_candidates=(cal_base / f"scry_v2_4b_seed{s}" / "calibration_profiles.json",),
                fallback_cal_raw=f"results/v21_phase1/calibration/scry_v2_4b_seed{s}/calibration_profiles.json",
                has_set_head=True,
                bs_d20=16,
                bs_d50=8,
                v2_cal_tag=f"scry_v2_4b_seed{s}",
            )
            for s in (42, 43, 44)
        ],
        "scry_v2_08b_3seed": [
            _hash_entry(
                label=f"scry_v2_08b_seed{s}",
                seed=s,
                ckpt_candidates=(f"scry_v2_0_8b_seed_{s}", f"scry_v2_08b_seed{s}", f"scry_v2_08b_seed_{s}"),
                cal_candidates=(cal_base / f"scry_v2_08b_seed{s}" / "calibration_profiles.json",),
                fallback_cal_raw=f"results/v21_phase1/calibration/scry_v2_08b_seed{s}/calibration_profiles.json",
                has_set_head=True,
                bs_d20=32,
                bs_d50=16,
            )
            for s in (42, 43, 44)
        ],
        "scry_v1_4b_3seed": [
            _hash_entry(
                label=f"scry_v1_4b_seed{s}",
                seed=s,
                ckpt_candidates=(f"scry_v1_4b_seed_{s}", f"scry_v1_4b_seed{s}"),
                cal_candidates=(cal_base / f"scry_v1_4b_seed{s}" / "calibration_profiles.json",),
                fallback_cal_raw=f"results/v21_phase1/calibration/scry_v1_4b_seed{s}/calibration_profiles.json",
                has_set_head=False,
                bs_d20=16,
                bs_d50=8,
            )
            for s in (42, 43, 44)
        ],
    }

    ext_oof_p = _locate_cal_file(
        [cal_base / "stage4_external_oof_kish_cal.json"],
        "results/v21_phase2/stage4_external_oof_kish_cal.json",
        "external:stage4_oof_kish",
    )
    ext_arms_out: Dict[str, Dict[str, str]] = {}
    for ea in REQUIRED_V21_EXTERNAL_ARMS:
        ea_p = _locate_cal_file(
            [cal_base / ea / "affine_sigmoid_cal.json"],
            f"results/v21_phase1/calibration/{ea}/affine_sigmoid_cal.json",
            f"external:{ea}",
        )
        ext_arms_out[ea] = {
            "path": to_portable_path(ea_p, root=root),
            "sha256": sha256_file(ea_p),
        }

    v21_m = load_v21_split_manifest()
    pkg_runner_shas = {rel: sha256_file(root / rel) for rel in PACKAGED_V21_RUNNER_CODE_PATHS}
    manifest_out: Dict[str, Any] = {
        "status": "V21_PRE_UNSEAL_FROZEN_SINGLE_OPERATING_POINT_LOCK",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sealed_splits_touched": 0,
        "sealed_target": f"v21_sealed_eval (N={EXPECTED_V21_SEALED_TOTAL_COUNT}, SHA-256 {EXPECTED_V21_SEALED_EVAL_SHA256})",
        "calibration_split": tpl["calibration_split"],
        "primary_focus_arm": tpl["primary_focus_arm"],
        "primary_profile": tpl["primary_profile"],
        "locked_training_recipe": tpl["locked_training_recipe"],
        "statistical_protocol": tpl["statistical_protocol"],
        "confirmatory_hypotheses": tpl["confirmatory_hypotheses"],
        "packaged_runner_code_sha256": pkg_runner_shas,
        "checkpoints": ckpts_out,
        "external_calibrations": {
            "stage4_external_oof_kish_cal_path": to_portable_path(ext_oof_p, root=root),
            "stage4_external_oof_kish_cal_sha256": sha256_file(ext_oof_p),
            "phase1_affine_sigmoid_cal": ext_arms_out,
        },
        "split_manifests": {
            "v21_sealed_eval_count": EXPECTED_V21_SEALED_TOTAL_COUNT,
            "v21_sealed_eval_sha256": EXPECTED_V21_SEALED_EVAL_SHA256,
            "v21_sealed_counts_by_dataset": dict(EXPECTED_V21_SEALED_COUNTS),
            "v21_sealed_sha256_by_dataset": {sk: v21_m["sha256"][sk] for sk in EXPECTED_V21_SEALED_COUNTS},
            "sealed_v2_2wiki_varcard_count": EXPECTED_SEALED_V2_2WIKI_VARCARD_COUNT,
            "sealed_v2_2wiki_varcard_sha256": EXPECTED_SEALED_V2_2WIKI_VARCARD_SHA256,
            "reserve_half2_count": EXPECTED_RESERVE_HALF2_COUNT,
            "reserve_half2_sha256": EXPECTED_RESERVE_HALF2_SHA256,
            "swe_verified_minus_lite_count": EXPECTED_SWE_SEALED_COUNT,
            "swe_verified_minus_lite_sha256": EXPECTED_SWE_SEALED_SHA256,
        },
    }
    _assert_no_candidates_key(manifest_out)
    out_p = _resolve_repo_path(root, str(out_path))
    _atomic_write_json(out_p, manifest_out)
    verify_v21_unseal_lock(
        manifest_path=out_p,
        repo_root=root,
        check_git_clean=False,
        write_receipt=False,
        verify_checkpoints_on_disk=True,
        ckpt_dir=ckpt_base,
    )
    return manifest_out


def _validate_provided_unseal_receipt(
    verified_receipt: Optional[Mapping[str, Any]],
    root: Path,
    receipt_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Validate an already-verified live unseal receipt dict and its persisted file on disk."""
    if not isinstance(verified_receipt, Mapping) or verified_receipt.get("stage") != "v21_sealed_eval":
        raise V21UnsealError(
            f"Missing or invalid verified_receipt for v21_sealed_eval: {(verified_receipt or {}).get('stage')!r}"
        )
    if (
        verified_receipt.get("v21_sealed_eval_sha256") != EXPECTED_V21_SEALED_EVAL_SHA256
        or int(verified_receipt.get("v21_sealed_eval_count", -1)) != EXPECTED_V21_SEALED_TOTAL_COUNT
    ):
        raise V21UnsealError("verified_receipt failed v21_sealed_eval count/SHA-256 validation")
    if (
        int(verified_receipt.get("sealed_v2_2wiki_varcard_hits", -1)) != 0
        or int(verified_receipt.get("reserve_half2_hits", -1)) != 0
        or int(verified_receipt.get("swe_verified_minus_lite_hits", -1)) != 0
    ):
        raise V21UnsealError("verified_receipt failed permanent 3-external-holdout 0-hit assertion")

    if receipt_path is not None:
        rec_p = _resolve_repo_path(root, str(receipt_path)).resolve()
    elif verified_receipt.get("receipt_file_path"):
        rec_p = _resolve_repo_path(root, str(verified_receipt["receipt_file_path"])).resolve()
    else:
        rec_p = (root / DEFAULT_V21_UNSEAL_RECEIPT).resolve()

    if not rec_p.is_file():
        raise V21UnsealError(f"Verified v2.1 unseal receipt file missing on disk: {rec_p}")
    disk_rec = json.loads(rec_p.read_text(encoding="utf-8"))
    if (
        disk_rec.get("stage") != "v21_sealed_eval"
        or disk_rec.get("v21_sealed_eval_sha256") != EXPECTED_V21_SEALED_EVAL_SHA256
        or disk_rec.get("manifest_sha256") != verified_receipt.get("manifest_sha256")
        or int(disk_rec.get("sealed_v2_2wiki_varcard_hits", -1)) != 0
        or int(disk_rec.get("reserve_half2_hits", -1)) != 0
        or int(disk_rec.get("swe_verified_minus_lite_hits", -1)) != 0
    ):
        raise V21UnsealError(f"On-disk v2.1 unseal receipt {rec_p} does not match verified_receipt")

    out = dict(verified_receipt)
    out["receipt_file_path"] = to_portable_path(rec_p, root=root)
    return out


def compute_sealed_overlap_hygiene(
    sealed_pools: Mapping[str, Sequence[Mapping[str, Any]]],
    stage1_1hop_bank: Sequence[Mapping[str, Any]],
    stage1_multihop_bank: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Compute shared-corpus gold overlap masks between training banks and sealed splits."""
    train_1h_gold_doc_ids: Dict[str, Set[str]] = {"nq": set(), "msmarco": set()}
    for it in stage1_1hop_bank:
        ds = str(it.get("dataset", "")).lower()
        bucket = "nq" if ds.startswith("nq") else ("msmarco" if ds.startswith("msmarco") else "")
        if not bucket:
            continue
        cands = it.get("candidates") or []
        for gi in it.get("gold_indices") or []:
            if 0 <= int(gi) < len(cands):
                did = str(cands[int(gi)].get("doc_id", cands[int(gi)].get("cid", ""))).strip()
                if did:
                    train_1h_gold_doc_ids[bucket].add(did)

    train_mh_gold_paras: Set[str] = set()
    train_mh_gold_titles: Set[str] = set()
    for it in stage1_multihop_bank:
        cands = it.get("candidates") or []
        for gi in it.get("gold_indices") or []:
            if 0 <= int(gi) < len(cands):
                c = cands[int(gi)]
                pk = normalize_paragraph_key(str(c.get("text", c.get("formatted", ""))))
                if pk:
                    train_mh_gold_paras.add(pk)
                nt = norm_title(str(c.get("title", "")))
                if nt:
                    train_mh_gold_titles.add(nt)

    report: Dict[str, Any] = {
        "stage1_1hop_gold_doc_counts": {k: len(v) for k, v in train_1h_gold_doc_ids.items()},
        "stage1_multihop_gold_para_count": len(train_mh_gold_paras),
        "stage1_multihop_gold_title_count": len(train_mh_gold_titles),
        "splits": {},
    }

    for split_key, bucket in (("nq_sealed_d50", "nq"), ("msmarco_sealed_d50", "msmarco")):
        items = list(sealed_pools.get(split_key) or [])
        ref_dids = train_1h_gold_doc_ids[bucket]
        overlap_ids: List[str] = []
        disjoint_mask: List[bool] = []
        for it in items:
            iid = str(it["item_id"])
            full_qrels = it.get("full_qrels") or {}
            pos_dids = {str(d) for d, rel in full_qrels.items() if int(rel) > 0}
            if not pos_dids:
                cands = it.get("candidates") or []
                pos_dids = {
                    str(cands[int(gi)].get("doc_id", ""))
                    for gi in (it.get("gold_indices") or [])
                    if 0 <= int(gi) < len(cands)
                }
            hit = bool(pos_dids & ref_dids)
            if hit:
                overlap_ids.append(iid)
            disjoint_mask.append(not hit)
        report["splits"][split_key] = {
            "n_total": len(items),
            "n_overlap": len(overlap_ids),
            "n_disjoint": sum(1 for x in disjoint_mask if x),
            "overlap_pct": round(100.0 * len(overlap_ids) / max(1, len(items)), 3),
            "overlap_item_ids": overlap_ids,
            "disjoint_mask": disjoint_mask,
        }

    for split_key in ("hotpotqa_sealed_d20", "2wiki_sealed_d20"):
        items = list(sealed_pools.get(split_key) or [])
        para_overlap_ids: List[str] = []
        title_overlap_ids: List[str] = []
        any_overlap_ids: List[str] = []
        disjoint_mask: List[bool] = []
        for it in items:
            iid = str(it["item_id"])
            cands = it.get("candidates") or []
            g_paras = {
                normalize_paragraph_key(str(cands[int(gi)].get("text", cands[int(gi)].get("formatted", ""))))
                for gi in (it.get("gold_indices") or [])
                if 0 <= int(gi) < len(cands)
            } - {""}
            g_titles = {
                norm_title(str(cands[int(gi)].get("title", "")))
                for gi in (it.get("gold_indices") or [])
                if 0 <= int(gi) < len(cands)
            } - {""}
            p_hit = bool(g_paras & train_mh_gold_paras)
            t_hit = bool(g_titles & train_mh_gold_titles)
            if p_hit:
                para_overlap_ids.append(iid)
            if t_hit:
                title_overlap_ids.append(iid)
            any_hit = p_hit or t_hit
            if any_hit:
                any_overlap_ids.append(iid)
            disjoint_mask.append(not any_hit)
        report["splits"][split_key] = {
            "n_total": len(items),
            "n_gold_para_overlap": len(para_overlap_ids),
            "n_gold_title_overlap": len(title_overlap_ids),
            "n_overlap": len(any_overlap_ids),
            "n_disjoint": sum(1 for x in disjoint_mask if x),
            "overlap_pct": round(100.0 * len(any_overlap_ids) / max(1, len(items)), 3),
            "overlap_item_ids": any_overlap_ids,
            "disjoint_mask": disjoint_mask,
        }

    return report


def resolve_hf_hub_dir(hf_hub_dir: Optional[Path] = None) -> Path:
    """Resolve local Hugging Face hub snapshot cache directory."""
    if hf_hub_dir is not None:
        return Path(hf_hub_dir)
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    default_host_cache = Path("/cache/huggingface/hub")
    if default_host_cache.is_dir():
        return default_host_cache
    return Path.home() / ".cache" / "huggingface" / "hub"


def _load_beir_zip_full_bm25_top100(
    zip_path: Path,
    raw_qids: Sequence[str],
    top_k: int = 100,
) -> Tuple[Dict[str, str], Dict[str, Dict[str, int]], Dict[str, List[Dict[str, Any]]]]:
    target_set = set(str(q) for q in raw_qids)
    qtext: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, int]] = {}
    doc_ids: List[str] = []
    doc_titles: List[str] = []
    doc_bodies: List[str] = []
    doc_formatted: List[str] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        q_mem = next(m for m in names if m.replace("\\", "/").endswith("queries.jsonl"))
        c_mem = next(m for m in names if m.replace("\\", "/").endswith("corpus.jsonl"))
        r_mem = next(m for m in names if m.replace("\\", "/").endswith("qrels/test.tsv"))

        with zf.open(q_mem, "r") as f:
            for raw_b in f:
                line = raw_b.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                row = json.loads(line)
                rq = str(row["_id"]).strip()
                if rq in target_set:
                    qtext[rq] = str(row["text"]).strip()

        with zf.open(r_mem, "r") as f:
            for line_no, raw_b in enumerate(f, start=1):
                line = raw_b.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 3:
                    parts = line.split()
                if len(parts) < 3 or (line_no == 1 and parts[0].lower() in ("query-id", "query_id", "qid")):
                    continue
                rq = str(parts[0]).strip()
                if rq in target_set:
                    qrels.setdefault(rq, {})[str(parts[1]).strip()] = int(float(parts[2]))

        with zf.open(c_mem, "r") as f:
            for raw_b in f:
                line = raw_b.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                row = json.loads(line)
                did = str(row["_id"]).strip()
                title = str(row.get("title", "")).strip()
                body = str(row.get("text", "")).strip()
                doc_ids.append(did)
                doc_titles.append(title)
                doc_bodies.append(body)
                doc_formatted.append(format_passage(title, body))

    bm25 = FastSparseBM25(doc_formatted, verbose=False)
    bm25_top100: Dict[str, List[Dict[str, Any]]] = {}
    for rq in raw_qids:
        counts = Counter(bm25_tokenize(qtext[str(rq)]))
        scores = bm25.score_all_weighted([(t, float(c)) for t, c in counts.items()])
        k_eff = min(int(top_k), len(doc_ids))
        top_idx = np.argpartition(scores, -k_eff)[-k_eff:]
        ordered = sorted(top_idx.tolist(), key=lambda i: (float(scores[i]), doc_ids[i]), reverse=True)
        bm25_top100[str(rq)] = [
            {
                "doc_id": doc_ids[i],
                "bm25_rank": rank_i + 1,
                "bm25_score": float(scores[i]),
                "title": doc_titles[i],
                "text": doc_bodies[i],
                "formatted": doc_formatted[i],
            }
            for rank_i, i in enumerate(ordered)
        ]
    del bm25
    return qtext, qrels, bm25_top100


def _build_msmarco_union_bm25_top100(
    top1000_path: Path,
    target_qids: Sequence[str],
    qtext_by_qid: Mapping[str, str],
    top_k: int = 100,
) -> Tuple[int, Dict[str, List[Dict[str, Any]]]]:
    target_set = set(target_qids)
    pid_to_idx: Dict[str, int] = {}
    unique_pids: List[str] = []
    unique_passages: List[str] = []
    cands_by_qid: Dict[str, List[int]] = {rq: [] for rq in target_qids}
    seen_by_qid: Dict[str, Set[str]] = {rq: set() for rq in target_qids}
    with open(top1000_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            rq, pid, _q, passage = str(parts[0]).strip(), str(parts[1]).strip(), parts[2], parts[3]
            p_idx = pid_to_idx.get(pid)
            if p_idx is None:
                p_idx = len(unique_passages)
                pid_to_idx[pid] = p_idx
                unique_pids.append(pid)
                unique_passages.append(format_passage("", passage))
            if rq in target_set and pid not in seen_by_qid[rq]:
                seen_by_qid[rq].add(pid)
                cands_by_qid[rq].append(p_idx)

    bm25 = FastSparseBM25(unique_passages, verbose=False)
    bm25_top: Dict[str, List[Dict[str, Any]]] = {}
    for rq in target_qids:
        counts = Counter(bm25_tokenize(qtext_by_qid[rq]))
        all_sc = bm25.score_all_weighted([(t, float(c)) for t, c in counts.items()])
        ordered = sorted(
            cands_by_qid[rq],
            key=lambda idx: (float(all_sc[idx]), unique_pids[idx]),
            reverse=True,
        )[: int(top_k)]
        bm25_top[rq] = [
            {
                "doc_id": unique_pids[idx],
                "bm25_rank": rank_i + 1,
                "bm25_score": float(all_sc[idx]),
                "title": "",
                "text": unique_passages[idx],
                "formatted": unique_passages[idx],
            }
            for rank_i, idx in enumerate(ordered)
        ]
    n_unique = len(unique_passages)
    del bm25
    return n_unique, bm25_top


def _find_cached_parquets(hf_hub_dir: Path, repo_slug: str, glob_pattern: str) -> List[Path]:
    base = hf_hub_dir / repo_slug / "snapshots"
    snaps = sorted([p for p in base.glob("*") if p.is_dir()])
    if not snaps:
        raise V21UnsealError(f"Could not locate cached HF snapshot directory under {base}")
    matches = sorted(snaps[-1].glob(glob_pattern))
    if not matches:
        raise V21UnsealError(f"Could not locate cached parquet {glob_pattern!r} under {snaps[-1]}")
    return matches


def _read_parquet_rows(paths: Sequence[Path], columns: Sequence[str]) -> List[Dict[str, Any]]:
    import pyarrow.parquet as pq

    rows: List[Dict[str, Any]] = []
    for p in paths:
        rows.extend(pq.read_table(p, columns=list(columns)).to_pylist())
    return rows


def _build_sealed_hotpotqa_d20_pools(
    hf_hub_dir: Path,
    sealed_ids: Sequence[str],
    seed: int = 42,
    target_k: int = 20,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from scry.data.pools import _build_hotpot_pools_from_rows, _norm_para_key

    pq_paths = _find_cached_parquets(hf_hub_dir, "datasets--hotpotqa--hotpot_qa", "distractor/validation-*.parquet")
    all_rows = _read_parquet_rows(pq_paths, ["id", "question", "answer", "type", "supporting_facts", "context"])
    by_id = {str(r["id"]): r for r in all_rows}
    sealed_rows = [by_id[str(iid)] for iid in sealed_ids]

    seen: Set[Tuple[str, str]] = set()
    corpus: List[Dict[str, str]] = []
    docs: List[str] = []
    for ex in all_rows:
        ctx = ex["context"]
        for t, s in zip(ctx["title"], ctx["sentences"]):
            ts, txts = str(t).strip(), " ".join(s).strip()
            k = _norm_para_key(ts, txts)
            if k not in seen:
                seen.add(k)
                corpus.append({"title": ts, "text": txts})
                docs.append(format_passage(ts, txts))
    bm25 = FastSparseBM25(docs, verbose=False)

    items = _build_hotpot_pools_from_rows(
        rows=sealed_rows,
        corpus=corpus,
        bm25=bm25,
        dataset_name="hotpotqa_sealed",
        seed=seed,
        target_k=target_k,
    )
    if len(items) != len(sealed_ids):
        raise V21UnsealError(
            f"hotpotqa_sealed item count mismatch: expected {len(sealed_ids)}, got {len(items)}"
        )
    for it in items:
        it["is_onehop"] = False
    nongold_pool = [
        {"title": c["title"], "text": c["text"], "formatted": format_passage(c["title"], c["text"]), "is_gold": False}
        for c in corpus[:4000]
    ]
    return items, nongold_pool


def _build_sealed_2wiki_d20_pools(
    hf_hub_dir: Path,
    sealed_ids: Sequence[str],
    seed: int = 42,
    target_k: int = 20,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from scry.data.pools import (
        _deterministic_rng as _pool_rng,
        _finalize_item,
        _norm_para_key,
        _select_backfill_distractors,
        assert_constant_pool_size,
    )

    val_paths = _find_cached_parquets(hf_hub_dir, "datasets--framolfese--2WikiMultihopQA", "data/validation-*.parquet")
    train_paths = _find_cached_parquets(hf_hub_dir, "datasets--framolfese--2WikiMultihopQA", "data/train-*.parquet")

    val_rows = _read_parquet_rows(val_paths, ["id", "question", "answer", "type", "supporting_facts", "context"])
    val_by_id = {str(r["id"]): r for r in val_rows}
    sealed_rows = [val_by_id[str(iid)] for iid in sealed_ids]

    train_rows = _read_parquet_rows(train_paths, ["context"])
    seen: Set[Tuple[str, str]] = set()
    train_corpus: List[Dict[str, str]] = []
    train_docs: List[str] = []
    for ex in train_rows:
        ctx = ex["context"]
        for t, s in zip(ctx["title"], ctx["sentences"]):
            ts, txts = str(t).strip(), " ".join(s).strip()
            k = _norm_para_key(ts, txts)
            if k not in seen:
                seen.add(k)
                train_corpus.append({"title": ts, "text": txts})
                train_docs.append(format_passage(ts, txts))
    bm25 = FastSparseBM25(train_docs, verbose=False)

    items_out: List[Dict[str, Any]] = []
    for ex in sealed_rows:
        iid = str(ex["id"])
        q_str = str(ex["question"]).strip()
        qtype = str(ex.get("type", "")).strip()
        ctx = ex["context"]
        t_to_txt = {str(t).strip(): " ".join(s).strip() for t, s in zip(ctx["title"], ctx["sentences"])}
        gold_titles = [
            str(t).strip()
            for t in dict.fromkeys(ex["supporting_facts"]["title"])
            if str(t).strip() in t_to_txt
        ]
        gold_title_to_hop = {t: h for h, t in enumerate(gold_titles)}
        gold_norm_set = {norm_title(t) for t in gold_titles}

        cands: List[Dict[str, Any]] = []
        existing_keys: Set[Tuple[str, str]] = set()
        for t, txt in t_to_txt.items():
            existing_keys.add(_norm_para_key(t, txt))
            cands.append(
                {
                    "cid": f"{iid}_{norm_title(t)[:32]}",
                    "title": t,
                    "text": txt,
                    "formatted": format_passage(t, txt),
                    "is_gold": t in gold_title_to_hop,
                    "hop_idx": gold_title_to_hop.get(t),
                }
            )
        rng = _pool_rng(seed, iid)
        need = target_k - len(cands)
        if need > 0:
            cands.extend(
                _select_backfill_distractors(
                    question=q_str,
                    need=need,
                    existing_keys=existing_keys,
                    forbidden_titles=gold_norm_set,
                    forbidden_texts=set(),
                    bm25=bm25,
                    corpus=train_corpus,
                    rng=rng,
                )
            )
        cands = cands[:target_k]
        rng.shuffle(cands)

        it_fin = _finalize_item(
            item_id=iid,
            dataset="2wiki_sealed",
            question=q_str,
            answer=str(ex["answer"]).strip(),
            aliases=[str(ex["answer"]).strip()],
            n_hops=len(gold_titles),
            candidates=cands,
            hop_bridge_info=[],
            dropout_mode="full",
            meta={"question_type": qtype, "gold_titles": gold_titles},
        )
        it_fin["is_onehop"] = False
        items_out.append(it_fin)

    if len(items_out) != len(sealed_ids):
        raise V21UnsealError(
            f"2wiki_sealed item count mismatch: expected {len(sealed_ids)}, got {len(items_out)}"
        )
    assert_permanent_v21_external_locks([it["item_id"] for it in items_out], context="v21_unseal:2wiki_sealed_d20")
    assert_constant_pool_size(items_out, expected_k=target_k, context="v21_unseal:2wiki_sealed_d20")
    nongold_pool = [
        {"title": c["title"], "text": c["text"], "formatted": format_passage(c["title"], c["text"]), "is_gold": False}
        for c in train_corpus[:4000]
    ]
    return items_out, nongold_pool


def unseal_v21_sealed_pools(
    manifest_path: Optional[Path | str] = None,
    verified_receipt: Optional[Mapping[str, Any]] = None,
    device: str = "cuda:0",
    cache_dir: Optional[Path] = None,
    repo_root: Optional[Path] = None,
    receipt_path: Optional[Path] = None,
    hf_hub_dir: Optional[Path] = None,
    data_v21_dir: Optional[Path] = None,
    n_workers: int = 16,
    bge_batch_size: int = 256,
) -> Dict[str, Any]:
    """Materialize all `v21_sealed_eval` (N = 4,702) pools offline after receipt validation."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = Path(repo_root).resolve() if repo_root is not None else REPO_ROOT
    _ = manifest_path
    receipt = _validate_provided_unseal_receipt(verified_receipt, root=root, receipt_path=receipt_path)

    cdir = Path(cache_dir).resolve() if cache_dir is not None else (root / DEFAULT_V21_SEALED_POOLS_CACHE).resolve()
    cdir.mkdir(parents=True, exist_ok=True)
    meta_p = cdir / "sealed_pools_manifest.json"
    pool_keys = (
        "nq_sealed_d50",
        "msmarco_sealed_d50",
        "fiqa_sealed_d50",
        "scidocs_sealed_d50",
        "trec_dl20_sealed_d50",
        "trec_dl20_verified_nonrel_d20",
        "hotpotqa_sealed_d20",
        "2wiki_sealed_d20",
        "mixed_1h_4h_sealed_intact_d20",
        "mixed_1h_4h_sealed_suff_view_d20",
        "overlap_hygiene",
    )
    if meta_p.is_file() and all((cdir / f"{k}.json").is_file() for k in pool_keys):
        cached = {k: json.loads((cdir / f"{k}.json").read_text(encoding="utf-8")) for k in pool_keys}
        cached["receipt"] = receipt
        return cached

    import torch
    from scry.eval.baselines import BGEM3PoolPredictor

    v21_m = load_v21_split_manifest()
    eff_v21_dir = Path(data_v21_dir).resolve() if data_v21_dir is not None else get_v21_data_cache_dir()
    raw_sealed_dir = eff_v21_dir / "raw_sealed_archives"
    nq_dir = eff_v21_dir / "nq"
    marco_dir = eff_v21_dir / "msmarco_dev"
    resolved_hf_hub_dir = resolve_hf_hub_dir(hf_hub_dir)

    def _strip_ns(ids: Sequence[str], prefix: str) -> List[str]:
        return [s[len(prefix) :] if s.startswith(prefix) else s for s in ids]

    nq_raw = _strip_ns(v21_m["nq_sealed_ids"], "nq:")
    mixed_nq_raw = _strip_ns(v21_m["mixed_nq_sealed_ids"], "nq:")
    marco_raw = _strip_ns(v21_m["msmarco_sealed_ids"], "msmarco:")
    mixed_marco_raw = _strip_ns(v21_m["mixed_msmarco_sealed_ids"], "msmarco:")
    fiqa_raw = _strip_ns(v21_m["fiqa_sealed_ids"], "fiqa:")
    mixed_fiqa_raw = _strip_ns(v21_m["mixed_fiqa_sealed_ids"], "fiqa:")
    scidocs_raw = _strip_ns(v21_m["scidocs_sealed_ids"], "scidocs:")
    dl20_raw = _strip_ns(v21_m["trec_dl20_sealed_ids"], "trec_dl20:")
    hp_ids = list(v21_m["hotpotqa_sealed_ids"])
    w2_ids = list(v21_m["2wiki_sealed_ids"])

    nq_set = set(nq_raw)
    nq_qtext: Dict[str, str] = {}
    with open(nq_dir / "queries.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rq = str(row["_id"]).strip()
            if rq in nq_set:
                nq_qtext[rq] = str(row["text"]).strip()
    nq_qrels: Dict[str, Dict[str, int]] = {}
    with open(nq_dir / "qrels" / "test.tsv", "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            parts = raw.strip().split("\t")
            if len(parts) < 3:
                parts = raw.strip().split()
            if len(parts) < 3 or (line_no == 1 and parts[0].lower() in ("query-id", "query_id", "qid")):
                continue
            rq = str(parts[0]).strip()
            if rq in nq_set:
                nq_qrels.setdefault(rq, {})[str(parts[1]).strip()] = int(float(parts[2]))

    _, _, nq_bm25_top100 = run_nq_global_bm25_top100(
        nq_dir / "corpus.jsonl",
        [(rq, nq_qtext[rq]) for rq in nq_raw],
        top_k=100,
        n_workers=n_workers,
    )

    marco_set = set(marco_raw)
    marco_qtext: Dict[str, str] = {}
    with open(marco_dir / "queries.dev.small.tsv", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 2 and str(parts[0]).strip() in marco_set:
                marco_qtext[str(parts[0]).strip()] = str(parts[1]).strip()
    marco_qrels: Dict[str, Dict[str, int]] = {}
    with open(marco_dir / "qrels.dev.small.tsv", "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 4 and str(parts[0]).strip() in marco_set:
                marco_qrels.setdefault(str(parts[0]).strip(), {})[str(parts[2]).strip()] = int(parts[3])

    _, marco_bm25_top100 = _build_msmarco_union_bm25_top100(
        marco_dir / "top1000.dev", marco_raw, marco_qtext, top_k=100
    )

    fiqa_qtext, fiqa_qrels, fiqa_bm25_top100 = _load_beir_zip_full_bm25_top100(
        raw_sealed_dir / "fiqa.zip", fiqa_raw, top_k=100
    )
    scidocs_qtext, scidocs_qrels, scidocs_bm25_top100 = _load_beir_zip_full_bm25_top100(
        raw_sealed_dir / "scidocs.zip", scidocs_raw, top_k=100
    )

    dl20_full_qrels = parse_trec_qrels_txt(raw_sealed_dir / "2020qrels-pass.txt")
    dl20_set = set(dl20_raw)
    dl20_pid_to_idx: Dict[str, int] = {}
    dl20_unique_pids: List[str] = []
    dl20_unique_passages: List[str] = []
    dl20_qtext: Dict[str, str] = {}
    dl20_cands_by_qid: Dict[str, List[int]] = {rq: [] for rq in dl20_raw}
    dl20_seen_by_qid: Dict[str, Set[str]] = {rq: set() for rq in dl20_raw}
    with gzip.open(
        raw_sealed_dir / "msmarco-passagetest2020-top1000.tsv.gz", "rt", encoding="utf-8", errors="replace"
    ) as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 4:
                continue
            rq, pid, q_s, passage = str(parts[0]).strip(), str(parts[1]).strip(), str(parts[2]).strip(), parts[3]
            p_idx = dl20_pid_to_idx.get(pid)
            if p_idx is None:
                p_idx = len(dl20_unique_passages)
                dl20_pid_to_idx[pid] = p_idx
                dl20_unique_pids.append(pid)
                dl20_unique_passages.append(format_passage("", passage))
            if rq in dl20_set:
                if rq not in dl20_qtext:
                    dl20_qtext[rq] = q_s
                if pid not in dl20_seen_by_qid[rq]:
                    dl20_seen_by_qid[rq].add(pid)
                    dl20_cands_by_qid[rq].append(p_idx)

    dl20_bm25 = FastSparseBM25(dl20_unique_passages, verbose=False)
    dl20_bm25_top100: Dict[str, List[Dict[str, Any]]] = {}
    dl20_nonrel_cands: Dict[str, List[Dict[str, Any]]] = {}
    for rq in dl20_raw:
        counts = Counter(bm25_tokenize(dl20_qtext[rq]))
        all_sc = dl20_bm25.score_all_weighted([(t, float(c)) for t, c in counts.items()])
        ordered_all = sorted(
            dl20_cands_by_qid[rq],
            key=lambda idx: (float(all_sc[idx]), dl20_unique_pids[idx]),
            reverse=True,
        )
        dl20_bm25_top100[rq] = [
            {
                "doc_id": dl20_unique_pids[idx],
                "bm25_rank": rank_i + 1,
                "bm25_score": float(all_sc[idx]),
                "title": "",
                "text": dl20_unique_passages[idx],
                "formatted": dl20_unique_passages[idx],
            }
            for rank_i, idx in enumerate(ordered_all[:100])
        ]
        qrels_q = dl20_full_qrels[rq]
        verified_zero = [
            {
                "doc_id": dl20_unique_pids[idx],
                "bm25_rank": rank_i + 1,
                "bm25_score": float(all_sc[idx]),
                "title": "",
                "text": dl20_unique_passages[idx],
                "formatted": dl20_unique_passages[idx],
            }
            for rank_i, idx in enumerate(ordered_all)
            if dl20_unique_pids[idx] in qrels_q and int(qrels_q[dl20_unique_pids[idx]]) == 0
        ]
        if len(verified_zero) >= 20:
            dl20_nonrel_cands[rq] = verified_zero[:100]
    del dl20_bm25

    bge_enc = BGEM3PoolPredictor(
        model_id="BAAI/bge-m3",
        device=device,
        dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
        max_length=512,
        local_files_only=True,
    )
    try:
        nq_reranked, nq_doc_embs = rerank_bm25_pools_with_bgem3(
            bge_enc, nq_qtext, nq_bm25_top100, nq_raw, batch_size=bge_batch_size
        )
        marco_reranked, marco_doc_embs = rerank_bm25_pools_with_bgem3(
            bge_enc, marco_qtext, marco_bm25_top100, marco_raw, batch_size=bge_batch_size
        )
        fiqa_reranked, fiqa_doc_embs = rerank_bm25_pools_with_bgem3(
            bge_enc, fiqa_qtext, fiqa_bm25_top100, fiqa_raw, batch_size=bge_batch_size
        )
        scidocs_reranked, _ = rerank_bm25_pools_with_bgem3(
            bge_enc, scidocs_qtext, scidocs_bm25_top100, scidocs_raw, batch_size=bge_batch_size
        )
        dl20_reranked, _ = rerank_bm25_pools_with_bgem3(
            bge_enc, dl20_qtext, dl20_bm25_top100, dl20_raw, batch_size=bge_batch_size
        )
        dl20_nonrel_qids = sorted(dl20_nonrel_cands.keys(), key=_natural_id_sort_key)
        dl20_nonrel_reranked, _ = (
            rerank_bm25_pools_with_bgem3(
                bge_enc, dl20_qtext, dl20_nonrel_cands, dl20_nonrel_qids, batch_size=bge_batch_size
            )
            if dl20_nonrel_qids
            else ({}, {})
        )
    finally:
        del bge_enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dpr_ans_map = load_dpr_nq_short_answers(nq_dir / "nq-test.qa.csv")

    nq_sealed_d50 = [
        build_1hop_pool_item(
            "nq",
            rq,
            nq_qtext[rq],
            nq_reranked[rq],
            nq_qrels.get(rq, {}),
            depth=50,
            shuffle_seed=None,
            dpr_aliases=dpr_ans_map.get(normalize_question_key(nq_qtext[rq])),
        )
        for rq in nq_raw
    ]
    msmarco_sealed_d50 = [
        build_1hop_pool_item("msmarco", rq, marco_qtext[rq], marco_reranked[rq], marco_qrels.get(rq, {}), depth=50)
        for rq in marco_raw
    ]
    fiqa_sealed_d50 = [
        build_1hop_pool_item("fiqa", rq, fiqa_qtext[rq], fiqa_reranked[rq], fiqa_qrels.get(rq, {}), depth=50)
        for rq in fiqa_raw
    ]
    scidocs_sealed_d50 = [
        build_1hop_pool_item("scidocs", rq, scidocs_qtext[rq], scidocs_reranked[rq], scidocs_qrels.get(rq, {}), depth=50)
        for rq in scidocs_raw
    ]
    trec_dl20_sealed_d50 = [
        build_1hop_pool_item(
            "trec_dl20",
            rq,
            dl20_qtext[rq],
            dl20_reranked[rq],
            dl20_full_qrels[rq],
            depth=50,
            rel_thresh_mrr=2,
        )
        for rq in dl20_raw
    ]
    trec_dl20_verified_nonrel_d20 = [
        build_1hop_pool_item(
            "trec_dl20",
            rq,
            dl20_qtext[rq],
            dl20_nonrel_reranked[rq],
            dl20_full_qrels[rq],
            depth=20,
            shuffle_seed=12345,
            rel_thresh_mrr=2,
            extra_meta={"verified_dense_nonrel": True},
        )
        for rq in dl20_nonrel_qids
    ]

    hotpotqa_sealed_d20, hp_nongold_pool = _build_sealed_hotpotqa_d20_pools(
        resolved_hf_hub_dir, hp_ids, seed=42, target_k=20
    )
    twowiki_sealed_d20, w2_nongold_pool = _build_sealed_2wiki_d20_pools(
        resolved_hf_hub_dir, w2_ids, seed=42, target_k=20
    )

    mixed_nq_d20 = [
        build_1hop_pool_item(
            "nq",
            rq,
            nq_qtext[rq],
            nq_reranked[rq],
            nq_qrels.get(rq, {}),
            depth=20,
            shuffle_seed=42,
            dpr_aliases=dpr_ans_map.get(normalize_question_key(nq_qtext[rq])),
        )
        for rq in mixed_nq_raw
    ]
    mixed_marco_d20 = [
        build_1hop_pool_item(
            "msmarco", rq, marco_qtext[rq], marco_reranked[rq], marco_qrels.get(rq, {}), depth=20, shuffle_seed=42
        )
        for rq in mixed_marco_raw
    ]
    mixed_fiqa_d20 = [
        build_1hop_pool_item(
            "fiqa", rq, fiqa_qtext[rq], fiqa_reranked[rq], fiqa_qrels.get(rq, {}), depth=20, shuffle_seed=42
        )
        for rq in mixed_fiqa_raw
    ]
    mixed_1h_4h_sealed_intact_d20 = (
        mixed_nq_d20 + mixed_marco_d20 + mixed_fiqa_d20 + hotpotqa_sealed_d20 + twowiki_sealed_d20
    )

    def _split_half(items_list: Sequence[Dict[str, Any]], tag: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        ordered = sorted(items_list, key=lambda it: _sha256_str(f"v21_sealed_suff_half:{tag}:{it['item_id']}"))
        half = len(ordered) // 2
        return ordered[:half], ordered[half : 2 * half]

    suff1_ids: List[str] = []
    suff0_items: List[Dict[str, Any]] = []
    for tag, sub_all, bm_map, emb_map in (
        ("nq", [it for it in mixed_nq_d20 if len(it["gold_indices"]) >= 1], nq_bm25_top100, nq_doc_embs),
        ("msmarco", [it for it in mixed_marco_d20 if len(it["gold_indices"]) >= 1], marco_bm25_top100, marco_doc_embs),
        ("fiqa", [it for it in mixed_fiqa_d20 if len(it["gold_indices"]) >= 1], fiqa_bm25_top100, fiqa_doc_embs),
    ):
        s1, s0 = _split_half(sub_all, tag)
        suff1_ids.extend(str(it["item_id"]) for it in s1)
        for it in s0:
            rq = str(it["meta"]["raw_qid"])
            s0_it, _ = build_denoised_1hop_suff0_pool(it, bm_map[rq], emb_map)
            suff0_items.append(s0_it)
    for tag, sub_all, ng_pool in (
        ("hotpotqa", hotpotqa_sealed_d20, hp_nongold_pool),
        ("2wiki", twowiki_sealed_d20, w2_nongold_pool),
    ):
        s1, s0 = _split_half(sub_all, tag)
        suff1_ids.extend(str(it["item_id"]) for it in s1)
        for it in s0:
            suff0_items.append(build_multihop_suff0_pool(it, ng_pool))

    mixed_1h_4h_sealed_suff_view_d20 = {
        "suff1_item_ids": suff1_ids,
        "suff0_items": suff0_items,
    }

    for nm, plist in (
        ("nq_sealed_d50", nq_sealed_d50),
        ("msmarco_sealed_d50", msmarco_sealed_d50),
        ("fiqa_sealed_d50", fiqa_sealed_d50),
        ("scidocs_sealed_d50", scidocs_sealed_d50),
        ("trec_dl20_sealed_d50", trec_dl20_sealed_d50),
        ("trec_dl20_verified_nonrel_d20", trec_dl20_verified_nonrel_d20),
        ("hotpotqa_sealed_d20", hotpotqa_sealed_d20),
        ("2wiki_sealed_d20", twowiki_sealed_d20),
        ("mixed_1h_4h_sealed_intact_d20", mixed_1h_4h_sealed_intact_d20),
        ("mixed_1h_4h_sealed_suff0", suff0_items),
    ):
        assert_permanent_v21_external_locks([it["item_id"] for it in plist], context=f"unseal_v21_sealed_pools:{nm}")

    s1_1h_candidates = (
        get_data_cache_dir() / "v21_stage1_1hop_bank.json",
        eff_v21_dir / "phase2_pools" / "stage1_1hop_bank_k20.json",
    )
    s1_mh_candidates = (
        get_data_cache_dir() / "v21_stage1_multihop_bank.json",
        eff_v21_dir / "phase2_pools" / "stage1_multihop_replay_k20.json",
    )
    s1_1h_p = next((p for p in s1_1h_candidates if p.is_file()), None)
    s1_mh_p = next((p for p in s1_mh_candidates if p.is_file()), None)
    s1_1h = json.loads(s1_1h_p.read_text(encoding="utf-8")) if s1_1h_p is not None else []
    s1_mh = json.loads(s1_mh_p.read_text(encoding="utf-8")) if s1_mh_p is not None else []

    out_bundle: Dict[str, Any] = {
        "nq_sealed_d50": nq_sealed_d50,
        "msmarco_sealed_d50": msmarco_sealed_d50,
        "fiqa_sealed_d50": fiqa_sealed_d50,
        "scidocs_sealed_d50": scidocs_sealed_d50,
        "trec_dl20_sealed_d50": trec_dl20_sealed_d50,
        "trec_dl20_verified_nonrel_d20": trec_dl20_verified_nonrel_d20,
        "hotpotqa_sealed_d20": hotpotqa_sealed_d20,
        "2wiki_sealed_d20": twowiki_sealed_d20,
        "mixed_1h_4h_sealed_intact_d20": mixed_1h_4h_sealed_intact_d20,
        "mixed_1h_4h_sealed_suff_view_d20": mixed_1h_4h_sealed_suff_view_d20,
    }
    out_bundle["overlap_hygiene"] = compute_sealed_overlap_hygiene(out_bundle, s1_1h, s1_mh)

    for k in pool_keys:
        _atomic_write_json(cdir / f"{k}.json", out_bundle[k], compact=(k != "overlap_hygiene"))
    _atomic_write_json(
        meta_p,
        {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "receipt_sha256": receipt["manifest_sha256"],
            "counts": {k: len(out_bundle[k]) if isinstance(out_bundle[k], list) else None for k in pool_keys},
        },
    )
    out_bundle["receipt"] = receipt
    return out_bundle
