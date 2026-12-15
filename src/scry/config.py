from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

MODEL_HUB_IDS: Dict[str, str] = {
    "qwen35_0.8b": "Qwen/Qwen3.5-0.8B",
    "qwen35_2b": "Qwen/Qwen3.5-2B",
    "qwen35_4b": "Qwen/Qwen3.5-4B",
    "qwen35_9b": "Qwen/Qwen3.5-9B",
    "llama31_8b": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral7b_v03": "mistralai/Mistral-7B-Instruct-v0.3",
    "qwen4_35b_a3b": "Qwen/Qwen4-35B-A3B",
    "bge_m3": "BAAI/bge-m3",
    "bge_reranker_v2_m3": "BAAI/bge-reranker-v2-m3",
    "jina_reranker_v3": "jinaai/jina-reranker-v3",
    "jina_reranker_v3_5": "jinaai/jina-reranker-v3.5",
    "qrranker_4b": "MindscapeRAG/QRRanker",
    "qwen3_reranker_4b": "Qwen/Qwen3-Reranker-4B",
    "blockrank_7b": "quicktensor/blockrank-msmarco-mistral-7b",
    "reasonrank_7b": "liuwenhan/reasonrank-7B",
}


def get_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parents[2], Path.cwd()):
        if (candidate / "artifacts").is_dir() or (candidate / "pyproject.toml").is_file():
            return candidate
    return here.parents[2]


def get_artifacts_dir() -> Path:
    env = os.environ.get("SCRY_ARTIFACTS_DIR")
    if env:
        p = Path(env).expanduser()
        if p.is_absolute():
            return p.resolve()
        if p.exists():
            return p.resolve()
        repo_cand = get_repo_root() / p
        if repo_cand.exists():
            return repo_cand.resolve()
        return p.resolve()
    return get_repo_root() / "artifacts"


def get_splits_dir() -> Path:
    return get_artifacts_dir() / "splits"


def get_calibration_dir() -> Path:
    return get_artifacts_dir() / "calibration"


def get_v21_calibration_dir() -> Path:
    return get_artifacts_dir() / "calibration_v21"


def get_pre_unseal_dir() -> Path:
    return get_artifacts_dir() / "pre_unseal"


def get_v2_results_dir(subdir: Optional[str] = None) -> Path:
    env = os.environ.get("SCRY_RESULTS_DIR")
    base = Path(env).expanduser().resolve() if env else (get_artifacts_dir() / "v2_results")
    return (base / subdir) if subdir else base


def get_v21_results_dir(subdir: Optional[str] = None) -> Path:
    env = os.environ.get("SCRY_V21_RESULTS_DIR")
    base = Path(env).expanduser().resolve() if env else (get_artifacts_dir() / "v21_results")
    return (base / subdir) if subdir else base


def get_ckpt_dir(subdir: Optional[str] = None) -> Path:
    env = os.environ.get("SCRY_CKPT_DIR")
    base = Path(env).expanduser().resolve() if env else (get_repo_root() / "checkpoints")
    return (base / subdir) if subdir else base


def get_data_cache_dir(subdir: Optional[str] = None) -> Path:
    env = os.environ.get("SCRY_DATA_CACHE")
    base = Path(env).expanduser().resolve() if env else (get_repo_root() / ".cache" / "scry")
    out = (base / subdir) if subdir else base
    out.mkdir(parents=True, exist_ok=True)
    return out


def get_v21_data_cache_dir(subdir: Optional[str] = None) -> Path:
    """Resolve the Scry 2.1 raw/pool cache root under `SCRY_DATA_CACHE/v21` (with legacy `data_cache/v21` fallback)."""
    legacy = get_repo_root() / "data_cache" / "v21"
    if not os.environ.get("SCRY_DATA_CACHE") and legacy.is_dir():
        out = (legacy / subdir) if subdir else legacy
        out.mkdir(parents=True, exist_ok=True)
        return out
    base = get_data_cache_dir("v21")
    out = (base / subdir) if subdir else base
    out.mkdir(parents=True, exist_ok=True)
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_p, p)


def load_json_artifact(path: Path) -> Any:
    p = Path(path)
    if p.exists():
        if p.suffix == ".gz":
            with gzip.open(p, "rt", encoding="utf-8") as f:
                return json.load(f)
        return json.loads(p.read_text(encoding="utf-8"))
    gz = Path(str(p) + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return json.load(f)
    raise FileNotFoundError(f"Artifact not found: {p} (nor {gz})")


def is_offline_mode() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("HF_DATASETS_OFFLINE", "").strip() in ("1", "true", "True")
        or os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in ("1", "true", "True")
    )


_HUB_ID_TO_TAG: Dict[str, str] = {hub_id: tag for tag, hub_id in MODEL_HUB_IDS.items()}


def resolve_model_id(model_id_or_tag: str) -> str:
    """Resolve a model tag or Hugging Face Hub ID via `SCRY_MODEL_<TAG>` and `SCRY_MODEL_DIR`.

    Accepts either a short tag from `MODEL_HUB_IDS` (e.g. `"qwen35_4b"`), a Hub ID
    (e.g. `"Qwen/Qwen3.5-4B"`), or an existing local filesystem path.
    """
    raw = str(model_id_or_tag)
    if Path(raw).expanduser().exists():
        return str(Path(raw).expanduser().resolve())

    if raw in MODEL_HUB_IDS:
        tag: Optional[str] = raw
        hub_id = MODEL_HUB_IDS[raw]
    elif raw in _HUB_ID_TO_TAG:
        tag = _HUB_ID_TO_TAG[raw]
        hub_id = raw
    else:
        tag = None
        hub_id = raw

    if tag is not None:
        norm = tag.upper().replace(".", "_").replace("-", "_")
        direct = os.environ.get("SCRY_MODEL_" + norm)
        if direct:
            return str(Path(direct).expanduser().resolve())

    model_dir = os.environ.get("SCRY_MODEL_DIR")
    if model_dir:
        root = Path(model_dir).expanduser().resolve()
        short_name = hub_id.split("/")[-1]
        candidates = []
        if tag is not None:
            candidates.append(root / tag)
        candidates.extend([root / short_name, root / hub_id])
        for cand in candidates:
            if cand.exists():
                return str(cand)

    return hub_id


def to_portable_path(path: Path | str, root: Optional[Path] = None) -> str:
    """Format a path relative to the repo root (or `~/...`) so JSON outputs avoid embedding `/home/<user>/`."""
    p_exp = Path(path).expanduser()
    p = p_exp.resolve()
    r = Path(root).expanduser().resolve() if root is not None else get_repo_root().resolve()
    try:
        return p.relative_to(r).as_posix()
    except ValueError:
        pass
    home_raw = Path.home()
    home_res = home_raw.resolve()
    try:
        return "~/" + p.relative_to(home_res).as_posix()
    except ValueError:
        pass
    if p_exp.is_absolute():
        try:
            return "~/" + p_exp.relative_to(home_raw).as_posix()
        except ValueError:
            pass
    return p.as_posix()


def resolve_split_manifest_path(filename: str) -> Path:
    cand = get_splits_dir() / filename
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"Split manifest not found: {cand}")


def resolve_physical_cuda_index(device: Any) -> Optional[int]:
    """Map a logical CUDA device spec (`'cuda:1'`, `torch.device('cuda:0')`) to a physical nvidia-smi GPU index."""
    dev_type = getattr(device, "type", None)
    dev_idx = getattr(device, "index", None)
    if dev_type is None:
        raw = str(device).strip().lower()
        if not raw.startswith("cuda"):
            return None
        if ":" in raw:
            try:
                dev_idx = int(raw.split(":", 1)[1])
            except ValueError:
                dev_idx = 0
        else:
            dev_idx = 0
    elif str(dev_type) != "cuda":
        return None
    logical = 0 if dev_idx is None else int(dev_idx)
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        parts = [tok.strip() for tok in cvd.split(",") if tok.strip()]
        if 0 <= logical < len(parts):
            try:
                return int(parts[logical])
            except ValueError:
                return logical
    return logical


def is_within_power_band(power_w: float, target_w: float = 600.0, tol_w: float = 5.0) -> bool:
    """Return True iff `power_w` lies within `target_w +/- tol_w` (default `600 +/- 5 W`)."""
    return (float(target_w) - float(tol_w)) <= float(power_w) <= (float(target_w) + float(tol_w))
