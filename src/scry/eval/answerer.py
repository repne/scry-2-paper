"""Frozen answering LLM evaluator (`Qwen3.5-4B`, `Qwen4-35B-A3B`, `Llama-3.1-8B`, etc.) with exact EM/F1 & token counting.

Matches Scry's exact `FEWSHOT_D2B` prompt template, chat headers
(`enable_thinking=False` for Qwen3.5/Qwen4), stop tokens, and batched greedy decoding.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from scry.config import get_data_cache_dir, resolve_model_id
from scry.eval.metrics import compute_em_and_f1

FEWSHOT_D2B = (
    "Answer the multi-hop question with ONLY the exact short answer (entity name, date, or number), nothing else.\n\n"
    "Question: What is the capital of the country where the inventor of the telephone was born?\nAnswer: Edinburgh\n\n"
    "Question: Who is the spouse of the director of Titanic?\nAnswer: Suzy Amis\n\n"
    "Question: In what year was the university attended by the author of 1984 founded?\nAnswer: 1440\n\n"
)

# Safe per-model greedy prediction memo keyed by (id(model), model_id, max_new_tokens, max_prompt_len, prompt),
# storing `(pred_str, prompt_toks, gen_toks, item_ms)` so memo hits replay true measured per-item decode latency.
# Cleared on every `load_frozen_answerer` / `load_stage2_frozen_answerer` call so freed `id(model)` addresses
# can never collide across loaded models.
_PROMPT_MEMO: Dict[Tuple[int, str, int, int, str], Tuple[str, int, int, float]] = {}

# Persistent disk-backed greedy decode memo keyed strictly by SHA-256 of
# `(model_id, max_new_tokens, max_prompt_len, prompt_str)` (ZERO item IDs or holdout metadata!).
_DISK_PROMPT_MEMO: Dict[str, Tuple[str, int, int, float]] = {}
_DISK_MEMO_LOADED_MODELS: set[str] = set()


def _get_answerer_memo_path(model_id: str) -> Path:
    base = get_data_cache_dir()
    slug = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(model_id)).strip("_") or "model"
    return base / "answerer_memo" / f"{slug}.jsonl"


def _prompt_memo_key_sha256(
    model_id: str,
    max_new_tokens: int,
    max_prompt_len: int,
    prompt_str: str,
) -> str:
    payload = f"{model_id}\0{int(max_new_tokens)}\0{int(max_prompt_len)}\0{prompt_str}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _ensure_disk_memo_loaded(model_id: str) -> None:
    mid = str(model_id)
    if mid in _DISK_MEMO_LOADED_MODELS:
        return
    _DISK_MEMO_LOADED_MODELS.add(mid)
    p = _get_answerer_memo_path(mid)
    if not p.is_file():
        return
    try:
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                k = str(rec["key_sha256"])
                _DISK_PROMPT_MEMO[k] = (
                    str(rec["pred_str"]),
                    int(rec["prompt_toks"]),
                    int(rec["gen_toks"]),
                    float(rec["item_ms"]),
                )
    except Exception:
        # Never crash evaluation on a truncated trailing line; valid prefix lines are already loaded.
        pass


def _append_disk_memo_rows(model_id: str, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    p = _get_answerer_memo_path(model_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows)
    try:
        import fcntl

        with p.open("a", encoding="utf-8") as f:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                f.write(payload)
                f.flush()
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
    except Exception:
        with p.open("a", encoding="utf-8") as f:
            f.write(payload)
            f.flush()


def clear_prompt_memo() -> None:
    """Clear the in-memory greedy answerer prediction memo (called automatically when loading a new answerer)."""
    _PROMPT_MEMO.clear()


def clear_disk_memo_cache() -> None:
    """Clear the in-process mirror of the disk memo (intended for tests or cache-path switching)."""
    _DISK_PROMPT_MEMO.clear()
    _DISK_MEMO_LOADED_MODELS.clear()


def is_offline_mode() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "True") or (
        os.environ.get("TRANSFORMERS_OFFLINE", "").strip() in ("1", "true", "True")
    )


def build_qa_prompt(question: str, raw_passages: Optional[Sequence[str]] = None) -> str:
    """Build exact `FEWSHOT_D2B` prompt matching `reading-before-writing`."""
    if raw_passages:
        ctx = "\n".join(f"[{i + 1}] {p}" for i, p in enumerate(raw_passages))
        return f"{FEWSHOT_D2B}Reference passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"
    return f"{FEWSHOT_D2B}Question: {question}\nAnswer:"


def _detect_answerer_family(
    model_id: str,
    model: Any = None,
    tok: Any = None,
) -> Dict[str, bool]:
    """Detect Qwen / Qwen4 / large-MoE answerer family from model config & tokenizer as well as `model_id`."""
    hints: List[str] = [str(model_id or "").lower()]
    archs: List[str] = []
    num_experts = 0

    cfg = getattr(model, "config", None) if model is not None else None
    if cfg is not None:
        for attr in ("model_type", "_name_or_path"):
            v = getattr(cfg, attr, None)
            if v:
                hints.append(str(v).lower())
        for a in list(getattr(cfg, "architectures", None) or []):
            archs.append(str(a))
            hints.append(str(a).lower())
        for attr in ("num_experts", "num_local_experts"):
            v = getattr(cfg, attr, None)
            if isinstance(v, int) and v > num_experts:
                num_experts = v
        tcfg = getattr(cfg, "text_config", None)
        if tcfg is not None:
            mt = getattr(tcfg, "model_type", None)
            if mt:
                hints.append(str(mt).lower())
            for attr in ("num_experts", "num_local_experts"):
                v = getattr(tcfg, attr, None)
                if isinstance(v, int) and v > num_experts:
                    num_experts = v

    if tok is not None:
        tn = getattr(tok, "name_or_path", None)
        if tn:
            hints.append(str(tn).lower())

    joined = " ".join(hints)
    is_qwen4 = ("qwen4" in joined) or any(a.startswith("Qwen4") for a in archs)
    is_qwen = is_qwen4 or ("qwen" in joined) or any("Qwen" in a for a in archs)
    is_large_moe = is_qwen4 or ("35b" in joined) or (num_experts >= 16)
    return {"is_qwen": is_qwen, "is_qwen4": is_qwen4, "is_large_moe": is_large_moe}


def get_chat_parts(tok: Any, model_id: str, model: Any = None) -> Tuple[str, str, Dict[str, Any]]:
    """Split a model's chat template into `(user_header, assistant_header, extra_kwargs)`."""
    fam = _detect_answerer_family(model_id, model=model, tok=tok)
    extra: Dict[str, Any] = {"enable_thinking": False} if fam["is_qwen"] else {}
    try:
        ch = tok.apply_chat_template(
            [{"role": "user", "content": "X"}],
            tokenize=False,
            add_generation_prompt=True,
            **extra,
        )
    except TypeError:
        extra = {}
        ch = tok.apply_chat_template(
            [{"role": "user", "content": "X"}],
            tokenize=False,
            add_generation_prompt=True,
        )
    user_hdr, asst_hdr = ch.split("X", 1)
    if fam["is_qwen4"]:
        asst_hdr = f"{asst_hdr}Answer:"
    return user_hdr, asst_hdr, extra


def get_stop_ids(tok: Any) -> set[int]:
    """Return EOS, EOT, and exact newline stop token IDs across BPE and SentencePiece tokenizers."""
    sids: set[int] = set()
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, (list, tuple)):
            sids.update(int(x) for x in tok.eos_token_id)
        else:
            sids.add(int(tok.eos_token_id))
    for special in ("<|eot_id|>", "<|end_of_text|>", "<|im_end|>", "</s>"):
        tid = tok.convert_tokens_to_ids(special)
        if tid is not None and tid != tok.unk_token_id and int(tid) >= 0:
            sids.add(int(tid))
    nl_ids = tok.encode("a\n", add_special_tokens=False)
    a_ids = tok.encode("a", add_special_tokens=False)
    if nl_ids and (not a_ids or nl_ids[-1] != a_ids[-1]):
        sids.add(int(nl_ids[-1]))
    return sids


def load_frozen_answerer(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    local_files_only: Optional[bool] = None,
    device_map: Optional[Any] = None,
    max_memory: Optional[Dict[Any, str]] = None,
) -> Tuple[Any, Any]:
    """Load a 100% frozen causal/conditional-generation LM + tokenizer in BF16 eval mode.

    Supports multi-GPU sharding via `device_map` + `max_memory` and automatically handles
    `Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) via `AutoModelForImageTextToText`,
    `grouped_mm` experts, and `use_kernels=False`.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    clear_prompt_memo()
    resolved_id = resolve_model_id(model_id)
    offline = is_offline_mode() if local_files_only is None else bool(local_files_only)
    cfg = AutoConfig.from_pretrained(resolved_id, trust_remote_code=True, local_files_only=offline)
    archs = list(getattr(cfg, "architectures", None) or [])
    is_qwen4_cg = any(a in ("Qwen4MoeForConditionalGeneration", "Qwen4ExpForConditionalGeneration") for a in archs)

    tok = AutoTokenizer.from_pretrained(resolved_id, trust_remote_code=True, local_files_only=offline)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    eff_device_map = device_map
    if eff_device_map is None and is_qwen4_cg and device.type == "cuda":
        idx = 0 if device.index is None else int(device.index)
        eff_device_map = {"": f"cuda:{idx}"}

    kwargs: Dict[str, Any] = {
        "dtype": dtype,
        "trust_remote_code": True,
        "local_files_only": offline,
    }
    if eff_device_map is not None:
        kwargs["device_map"] = eff_device_map
        if max_memory is not None:
            kwargs["max_memory"] = dict(max_memory)
        elif eff_device_map == "auto" and is_qwen4_cg and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
            kwargs["max_memory"] = {i: "65GiB" for i in range(torch.cuda.device_count())}

    if is_qwen4_cg:
        from transformers import AutoModelForImageTextToText

        use_eager_experts = os.environ.get("SCRY_QWEN4_EAGER_EXPERTS", "").strip() in ("1", "true", "True")
        if not use_eager_experts:
            cfg._experts_implementation = "grouped_mm"
            if getattr(cfg, "text_config", None) is not None:
                cfg.text_config._experts_implementation = "grouped_mm"
        model = AutoModelForImageTextToText.from_pretrained(resolved_id, config=cfg, use_kernels=False, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(resolved_id, **kwargs)

    if eff_device_map is None:
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


def _resolve_input_device(model: Any, fallback: torch.device) -> torch.device:
    """Resolve the model's input embedding device (critical for multi-GPU `device_map='auto'`)."""
    try:
        emb = model.get_input_embeddings()
        if emb is not None and hasattr(emb, "weight") and emb.weight is not None:
            dev = emb.weight.device
            if getattr(dev, "type", None) != "meta":
                return dev
    except Exception:
        pass
    return fallback


def _sync_cuda_for_model(model: Any, inp_dev: torch.device) -> None:
    """Synchronize only the CUDA device(s) occupied by `model` (from `hf_device_map` or `inp_dev`)."""
    if not torch.cuda.is_available():
        return
    dmap = getattr(model, "hf_device_map", None)
    if isinstance(dmap, dict) and dmap:
        cuda_indices: set[int] = set()
        for loc in dmap.values():
            if isinstance(loc, int):
                cuda_indices.add(loc)
            elif isinstance(loc, torch.device) and loc.type == "cuda":
                cuda_indices.add(0 if loc.index is None else int(loc.index))
            elif isinstance(loc, str) and loc.strip().lower().startswith("cuda"):
                d = torch.device(loc.strip().lower())
                cuda_indices.add(0 if d.index is None else int(d.index))
        for ci in sorted(cuda_indices):
            torch.cuda.synchronize(ci)
        return
    if isinstance(inp_dev, torch.device) and inp_dev.type == "cuda":
        torch.cuda.synchronize(inp_dev)


def _batch_tokenize_exact(tok: Any, texts: Sequence[str], chunk_size: int = 2048) -> List[List[int]]:
    """Fast batched tokenization with bit-exact parity to `[tok.encode(t, add_special_tokens=False)]`."""
    out: List[List[int]] = []
    for st in range(0, len(texts), chunk_size):
        chunk = list(texts[st : st + chunk_size])
        out.extend(tok(chunk, add_special_tokens=False)["input_ids"])
    return out


@torch.inference_mode()
def batched_greedy_decode(
    model: Any,
    tok: Any,
    prompts: Sequence[str],
    model_id: str,
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 20,
    max_prompt_len: int = 6144,
    return_latencies: bool = False,
    use_memo: bool = True,
    persist_memo: Optional[bool] = None,
) -> Any:
    """Chat-templated batched greedy decoding returning `(preds, prompt_toks, gen_toks)` (or + `item_ms`).

    Fast, bit-exact greedy decode:
      - Safe `_PROMPT_MEMO` + opt-in persistent SHA-256 JSONL disk memo (`data_cache/answerer_memo/<slug>.jsonl`,
        ZERO item IDs / ZERO holdout metadata) when `use_memo=True` and `persist_memo=True` (or
        `SCRY_PERSIST_ANSWERER_MEMO=1`); pass `use_memo=False` for solo latency benchmarks!
      - Batch tokenization + deterministic length sorting `(len(ids), orig_pos)` + exact index scatter.
      - Long prompts (`len > 2048`): `bs=1` for `qwen4`/`35b`, or consecutive equal-length batches up to
        `min(batch_size, 4)` for `<35B`, guaranteeing `min_q == max_q`.
      - Passes `attention_mask=None` STRICTLY AND ONLY when `min_q == max_q` (activating fused Flash/cuDNN
        SDPA with zero 4D mask); when `min_q != max_q`, preserves the exact left-padded mask path.
    """
    n = len(prompts)
    preds = [""] * n
    p_toks = [0] * n
    g_toks = [1] * n
    item_ms_list = [0.0] * n
    if n == 0:
        return (preds, p_toks, g_toks, item_ms_list) if return_latencies else (preds, p_toks, g_toks)

    mid_key = str(model_id)
    m_id = id(model)
    max_new = int(max_new_tokens)
    max_plen = int(max_prompt_len)
    bs_cap = max(1, int(batch_size))
    if persist_memo is None:
        eff_persist = os.environ.get("SCRY_PERSIST_ANSWERER_MEMO", "").strip() in ("1", "true", "True")
    else:
        eff_persist = bool(persist_memo)

    if use_memo and eff_persist:
        _ensure_disk_memo_loaded(mid_key)

    # 1. Serve memo hits & deduplicate remaining prompts while preserving exact original indices.
    uncached_prompt_to_indices: Dict[str, List[int]] = {}
    for idx, p in enumerate(prompts):
        p_str = str(p)
        cached = None
        if use_memo:
            mkey = (m_id, mid_key, max_new, max_plen, p_str)
            cached = _PROMPT_MEMO.get(mkey)
            if cached is None and eff_persist:
                dkey = _prompt_memo_key_sha256(mid_key, max_new, max_plen, p_str)
                cached = _DISK_PROMPT_MEMO.get(dkey)
                if cached is not None:
                    _PROMPT_MEMO[mkey] = cached
        if cached is not None:
            preds[idx], p_toks[idx], g_toks[idx], item_ms_list[idx] = cached
        else:
            uncached_prompt_to_indices.setdefault(p_str, []).append(idx)

    if not uncached_prompt_to_indices:
        return (preds, p_toks, g_toks, item_ms_list) if return_latencies else (preds, p_toks, g_toks)

    user_hdr, asst_hdr, _ = get_chat_parts(tok, model_id, model=model)
    stop_ids = get_stop_ids(tok)
    pad_id = (
        tok.pad_token_id
        if tok.pad_token_id is not None
        else (
            int(tok.eos_token_id)
            if not isinstance(tok.eos_token_id, list)
            else int(tok.eos_token_id[0])
        )
    )

    # 2. Batch-tokenize all unique uncached prompts and sort deterministically by (len, orig_order).
    uniq_prompts = list(uncached_prompt_to_indices.keys())
    full_texts = [f"{user_hdr}{p}{asst_hdr}" for p in uniq_prompts]
    raw_id_lists = _batch_tokenize_exact(tok, full_texts)

    entries: List[Tuple[int, int, str, List[int]]] = []
    for pos, (p_str, il) in enumerate(zip(uniq_prompts, raw_id_lists)):
        if len(il) > max_plen:
            il = il[-max_plen:]
        entries.append((len(il), pos, p_str, il))
    entries.sort(key=lambda x: (x[0], x[1]))

    # 3. Form batches: short (<= 2048) up to `bs_cap`; long (> 2048) strictly equal-length (1 for 35B, <= min(bs_cap, 4) for <35B).
    is_large_moe = _detect_answerer_family(mid_key, model=model, tok=tok)["is_large_moe"]
    long_bs_cap = 1 if is_large_moe else min(bs_cap, 4)
    batches: List[List[Tuple[int, int, str, List[int]]]] = []
    i = 0
    total_u = len(entries)
    while i < total_u:
        cur_len = entries[i][0]
        if cur_len > 2048:
            b_list = [entries[i]]
            i += 1
            while i < total_u and len(b_list) < long_bs_cap and entries[i][0] == cur_len:
                b_list.append(entries[i])
                i += 1
            batches.append(b_list)
        else:
            b_list = []
            while i < total_u and len(b_list) < bs_cap and entries[i][0] <= 2048:
                b_list.append(entries[i])
                i += 1
            batches.append(b_list)

    # 4. Run greedy decode per batch, measuring per-sub-batch wall time for true latency replay.
    inp_dev = _resolve_input_device(model, device)
    for batch in batches:
        bsz = len(batch)
        id_lists = [e[3] for e in batch]
        min_q = min(len(x) for x in id_lists)
        max_q = max(len(x) for x in id_lists)
        use_no_mask = (min_q == max_q)
        cpos = torch.arange(0, max_q, dtype=torch.long, device=inp_dev)

        _sync_cuda_for_model(model, inp_dev)
        t_batch0 = time.perf_counter()

        if use_no_mask:
            q_ids = torch.tensor(id_lists, dtype=torch.long, device=inp_dev)
            q_pos = cpos.unsqueeze(0).expand(bsz, max_q).contiguous()
            last_pos = torch.full((bsz,), max_q - 1, dtype=torch.long, device=inp_dev)
            cur_mask: Optional[torch.Tensor] = None
            out = model(
                input_ids=q_ids,
                attention_mask=None,
                cache_position=cpos,
                position_ids=q_pos,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
        else:
            q_ids = torch.full((bsz, max_q), pad_id, dtype=torch.long, device=inp_dev)
            q_mask = torch.zeros((bsz, max_q), dtype=torch.long, device=inp_dev)
            for b, x in enumerate(id_lists):
                q_ids[b, max_q - len(x) :] = torch.tensor(x, dtype=torch.long, device=inp_dev)
                q_mask[b, max_q - len(x) :] = 1
            q_pos = (q_mask.long().cumsum(-1) - 1).clamp(min=0)
            last_pos = q_pos[:, -1]
            cur_mask = q_mask
            out = model(
                input_ids=q_ids,
                attention_mask=q_mask,
                cache_position=cpos,
                position_ids=q_pos,
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )

        cache = getattr(out, "cache", None) or out.past_key_values
        nxt = torch.argmax(out.logits[:, -1, :], dim=-1).to(inp_dev)
        gen: List[List[int]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        cur_cpos = max_q

        for _ in range(max_new):
            nxt_list = nxt.tolist()
            all_done = True
            for b in range(bsz):
                if not finished[b]:
                    if nxt_list[b] in stop_ids:
                        finished[b] = True
                    else:
                        gen[b].append(int(nxt_list[b]))
                        all_done = False
            if all_done:
                break
            last_pos = last_pos + 1
            if not use_no_mask:
                assert cur_mask is not None
                cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=torch.long, device=inp_dev)], dim=1)
            out = model(
                input_ids=nxt.unsqueeze(1),
                attention_mask=None if use_no_mask else cur_mask,
                cache=cache,
                cache_position=torch.tensor([cur_cpos], dtype=torch.long, device=inp_dev),
                position_ids=last_pos.unsqueeze(1),
                use_cache=True,
                logits_to_keep=1,
                return_dict=True,
            )
            cache = getattr(out, "cache", None) or out.past_key_values
            nxt = torch.argmax(out.logits[:, -1, :], dim=-1).to(inp_dev)
            cur_cpos += 1

        _sync_cuda_for_model(model, inp_dev)
        per_item_ms = 1000.0 * (time.perf_counter() - t_batch0) / max(1, bsz)

        new_disk_rows: List[Dict[str, Any]] = []
        for b, (tok_len, _, p_str, _) in enumerate(batch):
            txt = tok.decode(gen[b], skip_special_tokens=True).strip()
            pred_str = txt.split("\n")[0].strip() if txt else ""
            gt = max(1, len(gen[b]))
            entry_t = (pred_str, int(tok_len), int(gt), float(per_item_ms))
            if use_memo:
                mkey = (m_id, mid_key, max_new, max_plen, p_str)
                _PROMPT_MEMO[mkey] = entry_t
                if eff_persist:
                    dkey = _prompt_memo_key_sha256(mid_key, max_new, max_plen, p_str)
                    if dkey not in _DISK_PROMPT_MEMO:
                        _DISK_PROMPT_MEMO[dkey] = entry_t
                        new_disk_rows.append(
                            {
                                "key_sha256": dkey,
                                "pred_str": pred_str,
                                "prompt_toks": int(tok_len),
                                "gen_toks": int(gt),
                                "item_ms": round(float(per_item_ms), 4),
                            }
                        )
            for orig_idx in uncached_prompt_to_indices[p_str]:
                preds[orig_idx] = pred_str
                p_toks[orig_idx] = int(tok_len)
                g_toks[orig_idx] = int(gt)
                item_ms_list[orig_idx] = float(per_item_ms)
        if new_disk_rows:
            _append_disk_memo_rows(mid_key, new_disk_rows)

    return (preds, p_toks, g_toks, item_ms_list) if return_latencies else (preds, p_toks, g_toks)


@torch.inference_mode()
def evaluate_answerer_on_selections(
    model: Any,
    tok: Any,
    model_id: str,
    questions: Sequence[str],
    aliases_list: Sequence[Sequence[str]],
    selected_passages_list: Sequence[Sequence[str]],
    device: torch.device,
    batch_size: int = 16,
    max_new_tokens: int = 20,
    max_prompt_len: int = 6144,
    use_memo: bool = True,
    persist_memo: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Run frozen answerer on per-item selected passages and return per-item EM/F1/token/latency stats."""
    prompts = [build_qa_prompt(q, ps) for q, ps in zip(questions, selected_passages_list)]
    preds, p_toks, g_toks, item_ms_list = batched_greedy_decode(
        model=model,
        tok=tok,
        prompts=prompts,
        model_id=model_id,
        device=device,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        max_prompt_len=max_prompt_len,
        return_latencies=True,
        use_memo=use_memo,
        persist_memo=persist_memo,
    )
    out: List[Dict[str, Any]] = []
    for pred, aliases, pt, gt, ims in zip(preds, aliases_list, p_toks, g_toks, item_ms_list):
        em, f1 = compute_em_and_f1(pred, aliases)
        out.append(
            {
                "pred_ans": pred,
                "em_hit": int(em),
                "f1": float(f1),
                "prompt_toks": int(pt),
                "gen_toks": int(gt),
                "answerer_ms": round(float(ims), 3),
            }
        )
    return out
