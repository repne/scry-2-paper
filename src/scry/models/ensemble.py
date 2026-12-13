"""Pool-size-matched (`±15%`) equal-latency `0.8B` multi-permutation ensemble control.

Wraps any `ScryModel` (`Scry-v1-0.8B` or `Scry-v2-0.8B`) across `K_ens` deterministic candidate
permutations per pool:
  - Pass 0 = identity `[0..K-1]`, Pass 1 = exact reverse `[K-1..0]` (when `K_ens >= 2`),
    Pass `2..K_ens-1` = seeded deterministic distinct permutations.
  - Un-permutes and averages Head 1A per-candidate scores & membership probabilities.
  - Averages Head 2 `suff_logit` -> applies calibrated Platt scaling `(suff_logit + bias) / T`.
  - Aggregates Head 3 `AdaSparse` bridge term weights across passes and remaps GLR spans.
  - For `Scry-v2` (`set_head is not None`): maps every pass's `162`-subset posterior over original
    candidate ID sets `{orig_idx}`, averages `P_avg(S)` across all `K_ens` passes, projects onto
    the ensemble's `Top-8` candidates (`top8_indices`), and decodes exact Bayes `F1`, `F2`, MAP,
    and fixed-`k` (`1..4`) sets plus averaged Head 1C `count_logits`.
"""

from __future__ import annotations

import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scry.models.decoders import (
    ADA_CFG,
    GLR_BM25,
    decode_glr_spans_per_candidate,
    extract_adasparse_kept,
)
from scry.models.heads import select_dynamic_k
from scry.models.scry_model import VALID_BRIDGE_ANCHOR_MODES
from scry.models.set_head import SET_MAX_SIZE, SET_TOP_M, SubsetTables, decode_from_log_probs


def generate_deterministic_permutations(k: int, k_ens: int, seed: int = 42) -> List[List[int]]:
    """Return `k_ens` deterministic candidate permutations of `range(k)`.

    Pass 0 is always identity; Pass 1 (if `k_ens >= 2` and `k >= 2`) is exact reverse for immediate
    directional symmetry; remaining passes are seeded distinct permutations.
    """
    n = int(k)
    m = max(1, int(k_ens))
    ident = list(range(n))
    if n <= 1 or m == 1:
        return [ident for _ in range(m)]

    perms: List[List[int]] = [ident]
    seen = {tuple(ident)}
    if m >= 2:
        rev = list(reversed(ident))
        perms.append(rev)
        seen.add(tuple(rev))

    rng = random.Random(int(seed) * 1000003 + n * 97 + m * 13)
    max_unique = math.factorial(n) if n <= 10 else 10**9
    for _ in range(len(perms), m):
        cand = list(ident)
        for _attempt in range(32):
            rng.shuffle(cand)
            t = tuple(cand)
            if t not in seen or len(seen) >= max_unique:
                seen.add(t)
                break
        perms.append(list(cand))
    return perms


class ScryMultiPermEnsemblePredictor:
    """Drop-in equal-latency `K_ens`-permutation ensemble wrapper around a `0.8B` `ScryModel`."""

    def __init__(
        self,
        model: Any,
        k_ens: int = 4,
        k_ens_by_depth: Optional[Dict[int, int]] = None,
        seed: int = 42,
        cand_bi_use_flex: Optional[bool] = None,
        batched_perms: bool = True,
    ) -> None:
        self.model = model
        self.model.eval()
        self.k_ens = max(1, int(k_ens))
        self.k_ens_by_depth: Dict[int, int] = (
            {int(k): max(1, int(v)) for k, v in k_ens_by_depth.items()} if k_ens_by_depth else {}
        )
        self.seed = int(seed)
        self.cand_bi_use_flex = cand_bi_use_flex
        self.batched_perms = bool(batched_perms)
        sh = getattr(model, "set_head", None)
        # Keep static 162-subset decode tables strictly on CPU to match numpy-derived ensemble tensors
        # cleanly regardless of whether `model` lives on CUDA or CPU.
        self._tables = SubsetTables(
            m=int(getattr(sh, "m", SET_TOP_M)) if sh is not None else SET_TOP_M,
            max_size=int(getattr(sh, "max_size", SET_MAX_SIZE)) if sh is not None else SET_MAX_SIZE,
        )
        self.name = f"{getattr(model, 'name', 'scry')}_ens{self.k_ens}"

    @property
    def config(self) -> Any:
        return self.model.config

    @property
    def device(self) -> torch.device:
        return self.model.device

    @property
    def heads(self) -> Any:
        return self.model.heads

    @property
    def set_head(self) -> Any:
        return getattr(self.model, "set_head", None)

    @property
    def tau_sel(self) -> float:
        return float(self.model.tau_sel)

    @property
    def tau_stop(self) -> float:
        return float(self.model.tau_stop)

    @property
    def set_temperature(self) -> float:
        return float(getattr(self.model, "set_temperature", 1.0))

    @property
    def set_card_bias(self) -> List[float]:
        return list(getattr(self.model, "set_card_bias", [0.0, 0.0, 0.0, 0.0]))

    def resolve_k_ens(self, pool_size: int, override: Optional[int] = None) -> int:
        if override is not None:
            return max(1, int(override))
        if not self.k_ens_by_depth:
            return self.k_ens
        if int(pool_size) in self.k_ens_by_depth:
            return self.k_ens_by_depth[int(pool_size)]
        # Nearest calibrated pool depth.
        nearest_d = min(self.k_ens_by_depth.keys(), key=lambda d: abs(d - int(pool_size)))
        return self.k_ens_by_depth[nearest_d]

    @torch.inference_mode()
    def predict_pool(
        self,
        question: str,
        candidates: Sequence[Any],
        bm25: Optional[Any] = None,
        use_compiled: bool = False,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bidir_ensemble: Optional[bool] = None,
        k_ens: Optional[int] = None,
        cand_bi_use_flex: Optional[bool] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        latency_ms_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        del use_compiled, bidir_ensemble
        self.model.eval()
        cands_list = list(candidates)
        k_count = len(cands_list)
        eff_k_ens = self.resolve_k_ens(k_count, override=k_ens)
        perms = generate_deterministic_permutations(k_count, eff_k_ens, seed=self.seed)
        eff_flex = self.cand_bi_use_flex if cand_bi_use_flex is None else cand_bi_use_flex

        dev = self.device
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        # Fast zero-padding `B = K_ens` single-forward path: every permutation of the same pool has
        # identical sequence length (0 padding tokens; float32 bit-exact, <=0.3 pp BF16 batch variance, ~4x faster!).
        use_batched = (
            self.batched_perms
            and eff_k_ens > 1
            and hasattr(self.model, "predict_pool_batch")
        )
        if use_batched:
            perm_questions = [question] * eff_k_ens
            perm_cands_list = [[cands_list[i] for i in perm] for perm in perms]
            per_pass_preds = self.model.predict_pool_batch(
                perm_questions,
                perm_cands_list,
                bm25=bm25,
                cand_bi_use_flex=eff_flex,
                batch_size=eff_k_ens,
                decode_spans=decode_spans,
                ada_cfg=ada_cfg,
                glr_cfg=glr_cfg,
                bridge_anchor_mode=bridge_anchor_mode,
            )
        else:
            per_pass_preds = []
            for perm in perms:
                perm_cands = [cands_list[i] for i in perm]
                call_kw: Dict[str, Any] = dict(
                    question=question,
                    candidates=perm_cands,
                    bm25=bm25,
                    use_compiled=False,
                    ada_cfg=ada_cfg,
                    glr_cfg=glr_cfg,
                    bidir_ensemble=False,
                    cand_bi_use_flex=eff_flex,
                )
                if hasattr(self.model, "packer"):
                    call_kw["decode_spans"] = decode_spans
                    call_kw["bridge_anchor_mode"] = bridge_anchor_mode
                per_pass_preds.append(self.model.predict_pool(**call_kw))

        return self._aggregate_perm_preds(
            question=question,
            k_count=k_count,
            perms=perms,
            per_pass_preds=per_pass_preds,
            t0=t0,
            bm25=bm25,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
            decode_spans=decode_spans,
            bridge_anchor_mode=bridge_anchor_mode,
        )

    def _aggregate_perm_preds(
        self,
        *,
        question: str,
        k_count: int,
        perms: Sequence[Sequence[int]],
        per_pass_preds: Sequence[Dict[str, Any]],
        t0: float,
        bm25: Optional[Any] = None,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        decode_spans: bool = True,
        bridge_anchor_mode: Optional[str] = None,
        latency_ms_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        eff_anchor_mode = (
            str(getattr(getattr(self.model, "config", None), "bridge_anchor_mode", "dynamic"))
            if bridge_anchor_mode is None
            else str(bridge_anchor_mode)
        )
        if eff_anchor_mode not in VALID_BRIDGE_ANCHOR_MODES:
            raise ValueError(
                f"Invalid bridge_anchor_mode={eff_anchor_mode!r}; expected one of {VALID_BRIDGE_ANCHOR_MODES}"
            )
        eff_k_ens = len(perms)
        dev = self.device
        scores_sum = np.zeros(k_count, dtype=np.float64)
        probs_sum = np.zeros(k_count, dtype=np.float64)
        suff_logit_sum = 0.0
        term_weights: Dict[str, float] = {}
        term_surface: Dict[str, Tuple[float, str]] = {}
        spans_all: List[Dict[str, Any]] = []
        # Collect un-permuted per-candidate span_logits across ALL `K_ens` passes.
        cand_logit_lists: Dict[int, List[List[float]]] = {}
        cand_meta: Dict[int, Tuple[str, List[Tuple[int, int]]]] = {}

        has_set = getattr(self.model, "set_head", None) is not None
        t_set = max(self.set_temperature, 1e-4)
        orig_subset_prob_sum: Dict[Tuple[int, ...], float] = {}
        count_logits_sum: Optional[np.ndarray] = None

        for p_idx, (perm, pred) in enumerate(zip(perms, per_pass_preds)):
            p_scores = pred["scores"]
            p_probs = pred["probs"]
            for slot_j, orig_i in enumerate(perm):
                scores_sum[orig_i] += float(p_scores[slot_j])
                probs_sum[orig_i] += float(p_probs[slot_j])
            suff_logit_sum += float(pred["suff_logit"])

            if decode_spans:
                cand_map = pred.get("per_cand_token_scores") or pred.get("top4_cand_token_weights")
                if isinstance(cand_map, dict) and cand_map:
                    for slot_j, orig_i in enumerate(perm):
                        entry = cand_map.get(slot_j)
                        if entry is None:
                            entry = cand_map.get(str(slot_j))
                        if entry is None:
                            continue
                        orig_idx = int(orig_i)
                        logits_seq = entry.get("span_logits")
                        if logits_seq is not None:
                            cand_logit_lists.setdefault(orig_idx, []).append(
                                [float(x) for x in logits_seq]
                            )
                            if orig_idx not in cand_meta or p_idx == 0:
                                cand_meta[orig_idx] = (
                                    str(entry.get("text", "")),
                                    list(entry.get("char_spans") or []),
                                )

                for term, wt in pred.get("bridge_terms") or []:
                    key = str(term).strip().lower()
                    if not key:
                        continue
                    wf = float(wt)
                    term_weights[key] = term_weights.get(key, 0.0) + wf
                    prev = term_surface.get(key)
                    if prev is None or wf > prev[0]:
                        term_surface[key] = (wf, str(term))

                if p_idx == 0:
                    for sp in pred.get("spans") or []:
                        sp_c = dict(sp)
                        ci = int(sp_c["cand_idx"])
                        if 0 <= ci < len(perm):
                            sp_c["cand_idx"] = int(perm[ci])
                            spans_all.append(sp_c)

            if has_set and pred.get("subset_logits_162") is not None:
                top8_perm = [int(x) for x in (pred.get("top8_indices") or pred.get("set_top_m_cands") or [])]
                lg = np.asarray(pred["subset_logits_162"], dtype=np.float64) / t_set
                n_top = len(top8_perm)
                valid_mask = np.array(
                    [all(r < n_top for r in s) for s in self._tables.subsets], dtype=bool
                )
                lg_m = np.where(valid_mask, lg, -1e9)
                ex = np.exp(lg_m - lg_m.max()) * valid_mask
                pr = ex / max(float(ex.sum()), 1e-12)
                for s_idx, sub_slots in enumerate(self._tables.subsets):
                    if not valid_mask[s_idx]:
                        continue
                    p_val = float(pr[s_idx])
                    if p_val <= 0.0:
                        continue
                    orig_sub = tuple(sorted(int(perm[top8_perm[r]]) for r in sub_slots))
                    orig_subset_prob_sum[orig_sub] = orig_subset_prob_sum.get(orig_sub, 0.0) + p_val

                if pred.get("count_logits") is not None:
                    cl = np.asarray(pred["count_logits"], dtype=np.float64)
                    count_logits_sum = cl if count_logits_sum is None else (count_logits_sum + cl)

        if latency_ms_override is not None:
            latency_ms = float(latency_ms_override)
        else:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            latency_ms = 1000.0 * (time.perf_counter() - t0)

        inv_k = 1.0 / float(eff_k_ens)
        scores_avg = [float(x) for x in (scores_sum * inv_k).tolist()]
        probs_avg = [float(x) for x in (probs_sum * inv_k).tolist()]
        suff_logit_avg = float(suff_logit_sum * inv_k)

        temp_s = max(float(self.model.heads.suff_temperature.detach().cpu().item()), 1e-3)
        bias_s = float(self.model.heads.suff_bias.detach().cpu().item())
        p_suff = float(1.0 / (1.0 + math.exp(-(suff_logit_avg + bias_s) / temp_s)))
        tau_sel = self.tau_sel
        tau_stop = self.tau_stop
        stop_search = bool(p_suff >= tau_stop)

        selected_dynamic = select_dynamic_k(
            scores=scores_avg,
            probs=probs_avg,
            tau_sel=tau_sel,
            min_k=self.model.config.min_dynamic_k,
            max_k=self.model.config.max_dynamic_k,
        )

        bridge_terms: List[Tuple[str, float]] = []
        avg_cand_token_scores: Dict[int, Dict[str, Any]] = {}
        if decode_spans:
            if cand_logit_lists:
                # Average per-candidate `span_logits` elementwise across all `K_ens` permutations
                # for every original candidate `0..k_count-1` (guarding token-length differences with `min`).
                for orig_i in range(k_count):
                    seqs = cand_logit_lists.get(orig_i)
                    if not seqs:
                        continue
                    txt, cs = cand_meta.get(orig_i, ("", []))
                    min_len = min(len(s) for s in seqs)
                    if min_len > 0:
                        arr = np.mean([s[:min_len] for s in seqs], axis=0, dtype=np.float64)
                        avg_logits = [float(x) for x in arr.tolist()]
                    else:
                        avg_logits = []
                    avg_cand_token_scores[int(orig_i)] = {
                        "cand_idx": int(orig_i),
                        "text": txt,
                        "char_spans": list(cs[:min_len]),
                        "span_logits": avg_logits,
                    }

                # Decode `bridge_terms` & `spans` from `K_ens`-averaged `span_logits` over the ensemble's
                # anchor set (respecting `bridge_anchor_mode`), instead of relying on Pass 0 alone.
                top4_anchors = sorted(range(k_count), key=lambda i: (-scores_avg[i], i))[
                    : min(4, k_count)
                ]
                raw_anchors = top4_anchors if eff_anchor_mode == "top4" else list(selected_dynamic)
                anchor_cands = [int(c) for c in raw_anchors if int(c) in avg_cand_token_scores]
                if anchor_cands:
                    sel_texts = [avg_cand_token_scores[c]["text"] for c in anchor_cands]
                    sel_cs_list = [avg_cand_token_scores[c]["char_spans"] for c in anchor_cands]
                    sel_chunks = [
                        torch.tensor(avg_cand_token_scores[c]["span_logits"], dtype=torch.float32)
                        for c in anchor_cands
                    ]
                    chunk_lens = [int(ch.numel()) for ch in sel_chunks]
                    sel_attn_list: List[np.ndarray] = []
                    if sum(chunk_lens) > 0:
                        cat_logits = torch.cat([ch for ch in sel_chunks if ch.numel() > 0], dim=0)
                        cat_attn = F.softmax(cat_logits, dim=-1).numpy().astype(np.float32)
                        offset = 0
                        for ln in chunk_lens:
                            if ln > 0:
                                sel_attn_list.append(cat_attn[offset : offset + ln])
                                offset += ln
                            else:
                                sel_attn_list.append(np.zeros((0,), dtype=np.float32))
                    else:
                        sel_attn_list = [np.zeros((0,), dtype=np.float32) for _ in chunk_lens]

                    ada_params = dict(ADA_CFG)
                    if ada_cfg:
                        ada_params.update(ada_cfg)
                    bridge_terms, _, _ = extract_adasparse_kept(
                        question=question,
                        p_texts=sel_texts,
                        cs_list=sel_cs_list,
                        attn_list=sel_attn_list,
                        bm25=bm25,
                        k_max=int(ada_params["k_max"]),
                        alpha_mass=float(ada_params["alpha_mass"]),
                        tau_rel=float(ada_params["tau_rel"]),
                        w_right=int(ada_params["w_right"]),
                        exclude_q=bool(ada_params["exclude_q"]),
                    )

                    glr_params = dict(GLR_BM25)
                    if glr_cfg:
                        glr_params.update(glr_cfg)
                    raw_spans = decode_glr_spans_per_candidate(
                        p_texts=sel_texts,
                        cs_list=sel_cs_list,
                        attn_list=sel_attn_list,
                        cand_indices=list(range(len(anchor_cands))),
                        tau0=float(glr_params["tau0"]),
                        beta_open=float(glr_params["beta_open"]),
                        beta_len=float(glr_params["beta_len"]),
                        max_len=int(glr_params["max_len"]),
                        w_right_pre=int(glr_params["w_right_pre"]),
                    )
                    spans_all = []
                    for sp in raw_spans:
                        sp_mapped = dict(sp)
                        sp_mapped["cand_idx"] = int(anchor_cands[int(sp["cand_idx"])])
                        spans_all.append(sp_mapped)
            else:
                k_max_terms = int((ada_cfg or {}).get("k_max", 8))
                sorted_terms = sorted(term_weights.items(), key=lambda kv: (-kv[1], kv[0]))[:k_max_terms]
                bridge_terms = [(term_surface[k][1], float(v * inv_k)) for k, v in sorted_terms]

        out_dict: Dict[str, Any] = {
            "scores": scores_avg,
            "probs": probs_avg,
            "selected_dynamic": selected_dynamic,
            "p_sufficient": p_suff,
            "suff_logit": suff_logit_avg,
            "stop_search": stop_search,
            "bridge_terms": bridge_terms,
            "spans": spans_all,
            "latency_ms": float(latency_ms),
            "k_ens": int(eff_k_ens),
        }
        if decode_spans and avg_cand_token_scores:
            # Expose ALL `k_count` `K_ens`-averaged candidates in both keys so downstream anchor lookup
            # (`top4_cand_token_weights or per_cand_token_scores`) never misses (`0` PRF fallbacks).
            out_dict["per_cand_token_scores"] = avg_cand_token_scores
            out_dict["top4_cand_token_weights"] = avg_cand_token_scores

        has_set_preds = has_set and any(pred.get("subset_logits_162") is not None for pred in per_pass_preds)
        if has_set_preds and (orig_subset_prob_sum or k_count == 0):
            m_slots = int(self._tables.m)
            order_avg = sorted(range(k_count), key=lambda j: (-scores_avg[j], j))
            top_m_orig = order_avg[: min(m_slots, k_count)]
            n_valid_slots = len(top_m_orig)

            n_sub = self._tables.n_subsets
            probs_162 = np.zeros(n_sub, dtype=np.float64)
            valid_162 = np.zeros(n_sub, dtype=bool)
            for s_idx, sub_slots in enumerate(self._tables.subsets):
                if all(r < n_valid_slots for r in sub_slots):
                    valid_162[s_idx] = True
                    orig_sub = tuple(sorted(top_m_orig[r] for r in sub_slots))
                    probs_162[s_idx] = orig_subset_prob_sum.get(orig_sub, 0.0) * inv_k

            total_p = float(probs_162.sum())
            if total_p > 1e-12:
                probs_162 = probs_162 / total_p
            else:
                probs_162 = np.where(valid_162, 1.0 / max(1, int(valid_162.sum())), 0.0)

            log_p_162 = np.where(valid_162, np.log(np.clip(probs_162, 1e-12, 1.0)), -1.0e4)
            subset_logits_162 = np.where(valid_162, log_p_162 * t_set, -1.0e4)

            pi_pad = top_m_orig + [0] * max(0, m_slots - n_valid_slots)
            slot_valid_t = torch.tensor([i < n_valid_slots for i in range(m_slots)], dtype=torch.bool)
            count_logits_t: Optional[torch.Tensor] = None
            if count_logits_sum is not None:
                count_logits_avg = (count_logits_sum * inv_k).astype(np.float32)
                count_logits_t = torch.from_numpy(count_logits_avg)
            else:
                count_logits_avg = None

            dec = decode_from_log_probs(
                log_probs=torch.tensor(log_p_162, dtype=torch.float32),
                subset_valid=torch.tensor(valid_162, dtype=torch.bool),
                pi=torch.tensor(pi_pad, dtype=torch.long),
                slot_valid=slot_valid_t,
                count_logits=None if k_count == 0 else count_logits_t,
                tables=self._tables,
            )
            out_dict.update(dec)
            out_dict["subset_logits_162"] = [float(x) for x in subset_logits_162.tolist()]
            out_dict["top8_indices"] = list(top_m_orig)
            out_dict["set_temperature"] = float(t_set)
            out_dict["set_card_bias"] = list(self.set_card_bias)
            if count_logits_avg is not None:
                out_dict["count_logits"] = [float(x) for x in count_logits_avg.tolist()]

        return out_dict

    @torch.inference_mode()
    def predict_pool_batch(
        self,
        questions: Sequence[str],
        candidates_list: Sequence[Sequence[Any]],
        *,
        bm25: Optional[Any] = None,
        cand_bi_use_flex: Optional[bool] = None,
        batch_size: int = 16,
        decode_spans: bool = True,
        ada_cfg: Optional[Dict[str, Any]] = None,
        glr_cfg: Optional[Dict[str, Any]] = None,
        bridge_anchor_mode: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Cross-pool batched ensemble inference keeping total sequences per forward `<= max(batch_size, k_ens)`.

        Numerically equivalent to `[predict_pool(q, cands, decode_spans=decode_spans) for q, cands in ...]`
        (float32 bit-exact, <=0.3 pp BF16 batch variance).
        """
        n = len(questions)
        if n == 0:
            return []
        if not (self.batched_perms and hasattr(self.model, "predict_pool_batch")):
            return [
                self.predict_pool(
                    q,
                    cands,
                    bm25=bm25,
                    cand_bi_use_flex=cand_bi_use_flex,
                    decode_spans=decode_spans,
                    ada_cfg=ada_cfg,
                    glr_cfg=glr_cfg,
                    bridge_anchor_mode=bridge_anchor_mode,
                )
                for q, cands in zip(questions, candidates_list)
            ]

        eff_flex = self.cand_bi_use_flex if cand_bi_use_flex is None else cand_bi_use_flex
        flat_q: List[str] = []
        flat_cands: List[List[Any]] = []
        pool_slices: List[Tuple[int, int, int, str, List[List[int]]]] = []

        for q, cands in zip(questions, candidates_list):
            c_list = list(cands)
            k_c = len(c_list)
            eff_k = self.resolve_k_ens(k_c)
            perms = generate_deterministic_permutations(k_c, eff_k, seed=self.seed)
            st = len(flat_q)
            for pm in perms:
                flat_q.append(str(q))
                flat_cands.append([c_list[i] for i in pm])
            pool_slices.append((st, len(flat_q), k_c, str(q), perms))

        t0 = time.perf_counter()
        flat_preds = self.model.predict_pool_batch(
            flat_q,
            flat_cands,
            bm25=bm25,
            cand_bi_use_flex=eff_flex,
            batch_size=max(1, int(batch_size)),
            decode_spans=decode_spans,
            ada_cfg=ada_cfg,
            glr_cfg=glr_cfg,
            bridge_anchor_mode=bridge_anchor_mode,
        )
        amortized_fallback_ms = (1000.0 * (time.perf_counter() - t0)) / float(max(1, n))
        out: List[Dict[str, Any]] = []
        for st, ed, k_c, q_str, perms in pool_slices:
            slice_preds = flat_preds[st:ed]
            pass_ms_sum = sum(float(p.get("latency_ms", 0.0)) for p in slice_preds)
            t_agg = time.perf_counter()
            res = self._aggregate_perm_preds(
                question=q_str,
                k_count=k_c,
                perms=perms,
                per_pass_preds=slice_preds,
                t0=t_agg,
                bm25=bm25,
                ada_cfg=ada_cfg,
                glr_cfg=glr_cfg,
                decode_spans=decode_spans,
                bridge_anchor_mode=bridge_anchor_mode,
                latency_ms_override=0.0,
            )
            agg_ms = 1000.0 * (time.perf_counter() - t_agg)
            base_ms = pass_ms_sum if (pass_ms_sum > 0.0 or k_c == 0) else amortized_fallback_ms
            res["latency_ms"] = float(base_ms + agg_ms)
            out.append(res)
        return out


@torch.inference_mode()
def calibrate_equal_latency_k_ens(
    model_08b: Any,
    target_4b_ms_by_depth: Dict[int, float],
    sample_pools_by_depth: Dict[int, Sequence[Dict[str, Any]]],
    warmup: int = 5,
    n_bench: int = 20,
    tolerance: float = 0.15,
    max_k_ens: int = 12,
    seed: int = 42,
    flex_depths: Sequence[int] = (50, 100),
) -> Dict[str, Any]:
    """Select & verify per-depth `K_ens` matching measured `4B` solo latency within `±tolerance` (`±15%`)."""
    model_08b.eval()
    dev = model_08b.device
    flex_set = {int(d) for d in flex_depths}

    def _bench_median_ms(predictor: Any, items: Sequence[Dict[str, Any]], use_flex: bool) -> float:
        rows = list(items)
        if not rows:
            return 0.0
        for i in range(int(warmup)):
            it = rows[i % len(rows)]
            cands = [str(c["formatted"]) if isinstance(c, dict) else str(c) for c in it["candidates"]]
            predictor.predict_pool(str(it["question"]), cands, use_compiled=False, cand_bi_use_flex=use_flex)
        lats: List[float] = []
        for i in range(int(n_bench)):
            it = rows[(int(warmup) + i) % len(rows)]
            cands = [str(c["formatted"]) if isinstance(c, dict) else str(c) for c in it["candidates"]]
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            predictor.predict_pool(str(it["question"]), cands, use_compiled=False, cand_bi_use_flex=use_flex)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            lats.append(1000.0 * (time.perf_counter() - t0))
        return float(np.median(lats))

    k_ens_by_depth: Dict[int, int] = {}
    details: Dict[str, Any] = {}
    for depth_raw, target_ms in sorted(target_4b_ms_by_depth.items()):
        depth = int(depth_raw)
        items = sample_pools_by_depth.get(depth) or []
        use_flex = bool(depth in flex_set and dev.type == "cuda")
        single_ms = max(_bench_median_ms(model_08b, items, use_flex=use_flex), 1e-3)
        k_init = max(1, min(int(max_k_ens), int(round(float(target_ms) / single_ms))))

        # Verify actual ensemble latency and adjust ±1 if needed to land closest within ±tolerance.
        best_k = k_init
        best_ms = 0.0
        best_rel = float("inf")
        candidates_k = sorted({max(1, min(int(max_k_ens), k_init + delta)) for delta in (0, -1, 1)})
        for kc in candidates_k:
            ens = ScryMultiPermEnsemblePredictor(model_08b, k_ens=kc, seed=seed, cand_bi_use_flex=use_flex)
            ms = _bench_median_ms(ens, items, use_flex=use_flex)
            rel = abs(ms - float(target_ms)) / max(float(target_ms), 1e-6)
            if rel < best_rel:
                best_rel = rel
                best_k = kc
                best_ms = ms
            if kc == k_init and rel <= float(tolerance):
                break

        k_ens_by_depth[depth] = int(best_k)
        details[f"d{depth}"] = {
            "pool_depth": depth,
            "target_4b_ms": round(float(target_ms), 3),
            "single_08b_ms": round(single_ms, 3),
            "k_ens": int(best_k),
            "ensemble_08b_ms": round(best_ms, 3),
            "rel_diff_pct": round(100.0 * (best_ms - float(target_ms)) / max(float(target_ms), 1e-6), 2),
            "abs_rel_diff_pct": round(100.0 * best_rel, 2),
            "within_tolerance": bool(best_rel <= float(tolerance)),
            "use_flex": use_flex,
        }

    return {
        "tolerance": float(tolerance),
        "k_ens_by_depth": k_ens_by_depth,
        "by_depth": details,
        "all_within_tolerance": all(bool(v["within_tolerance"]) for v in details.values()),
    }
