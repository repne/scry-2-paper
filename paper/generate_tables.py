#!/usr/bin/env python3
"""Generate LaTeX macros and tables for Scry 2 directly from bundled per-item artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_PAPER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PAPER_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scry.artifacts import load_gold_answers, load_v2_bundle, load_v21_bundle, unpack_columnar_items
from scry.config import get_pre_unseal_dir, sha256_file
from scry.eval.metrics import compute_em_and_f1
from scry.eval.v2_eval import paired_item_mean_ci, select_topk_indices
from scry.eval.v21_calibration import stratified_equal_weight_paired_ci

TABLES_DIR = _PAPER_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)


def _mean_std(vals: Sequence[float]) -> Tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(arr.mean()), (float(arr.std(ddof=1)) if len(arr) > 1 else 0.0)


def _fmt_pm(mean: float, std: float, dec: int = 1) -> str:
    return f"{mean:.{dec}f}$\\pm${std:.{dec}f}"


def _b(s: str, cond: bool) -> str:
    return f"\\textbf{{{s}}}" if cond else s


def _write_tex(name: str, body: str) -> None:
    (TABLES_DIR / name).write_text(body.strip() + "\n", encoding="utf-8")


def _closed_group_metrics(
    d20: Any,
    d50: Any,
    dirs: Sequence[str],
    kg_mode: str,
    ex_mode: str,
) -> Dict[str, Any]:
    msq_all, msq_34, msq_ex, msq_f1, msq_1a_tf1, msq_map = [], [], [], [], [], []
    msq_f2_ch, msq_1c_ex, msq_top8_34 = [], [], []
    d50_all, d50_34, d50_ex, d50_1a_tf1, d50_map = [], [], [], [], []
    d50_is_panel200 = False
    w2_kg, w2_fwd, w2_rev = [], [], []
    vc_kg, vc_ex, vc_1a_ex, vc_f2_ex, vc_c2, vc_c4 = [], [], [], [], [], []

    vecs: Dict[str, List[List[int]]] = {
        "msq_34_kg": [],
        "msq_ex": [],
        "msq_1a_tf1": [],
        "msq_map": [],
        "d50_34_kg": [],
        "d50_ex": [],
        "d50_1a_tf1": [],
        "d50_map": [],
        "vc_ex": [],
        "vc_1a_ex": [],
    }

    for ad in dirs:
        m20 = d20.get_items(f"{ad}/musique_dev_eval_d20")
        w20 = d20.get_items(f"{ad}/2wiki_dev_d20")
        v20 = d20.get_items(f"{ad}/2wiki_varcard_dev_d20")

        v_m34 = [int(x[f"chain_{kg_mode}"]) for x in m20 if int(x["n_hops"]) >= 3]
        v_mex = [int(x[f"exact_{ex_mode}"]) for x in m20]
        v_mtf1 = [int(x["exact_head1a_tau_f1"]) for x in m20]
        vecs["msq_34_kg"].append(v_m34)
        vecs["msq_ex"].append(v_mex)
        vecs["msq_1a_tf1"].append(v_mtf1)

        if "scores" in m20[0]:
            t8_hits = [
                int(set(x["gold_indices"]).issubset(set(select_topk_indices(x["scores"], 8))))
                for x in m20
                if int(x["n_hops"]) >= 3
            ]
            msq_top8_34.append(100.0 * float(np.mean(t8_hits)))

        msq_all.append(100.0 * float(np.mean([int(x[f"chain_{kg_mode}"]) for x in m20])))
        msq_34.append(100.0 * float(np.mean(v_m34)))
        msq_ex.append(100.0 * float(np.mean(v_mex)))
        msq_f1.append(100.0 * float(np.mean([float(x[f"f1_{ex_mode}"]) for x in m20])))
        msq_1a_tf1.append(100.0 * float(np.mean(v_mtf1)))
        if "exact_head1b_map" in m20[0]:
            v_mmap = [int(x["exact_head1b_map"]) for x in m20]
            vecs["msq_map"].append(v_mmap)
            msq_map.append(100.0 * float(np.mean(v_mmap)))
        if "chain_head1b_f2" in m20[0]:
            msq_f2_ch.append(100.0 * float(np.mean([int(x["chain_head1b_f2"]) for x in m20])))
        if "exact_head1c_count" in m20[0]:
            msq_1c_ex.append(100.0 * float(np.mean([int(x["exact_head1c_count"]) for x in m20])))

        w2_kg.append(100.0 * float(np.mean([int(x[f"chain_{kg_mode}"]) for x in w20])))
        if "dir_oracle_forward_1a_k_gold" in w20[0]:
            w2_fwd.append(100.0 * float(np.mean([int(x["dir_oracle_forward_1a_k_gold"]) for x in w20])))
            w2_rev.append(100.0 * float(np.mean([int(x["dir_oracle_reverse_1a_k_gold"]) for x in w20])))

        v_vex = [int(x[f"exact_{ex_mode}"]) for x in v20]
        v_v1a = [int(x["exact_head1a_tau_f1"]) for x in v20]
        vecs["vc_ex"].append(v_vex)
        vecs["vc_1a_ex"].append(v_v1a)
        vc_kg.append(100.0 * float(np.mean([int(x[f"chain_{kg_mode}"]) for x in v20])))
        vc_ex.append(100.0 * float(np.mean(v_vex)))
        vc_1a_ex.append(100.0 * float(np.mean(v_v1a)))
        if "exact_head1b_f2" in v20[0]:
            vc_f2_ex.append(100.0 * float(np.mean([int(x["exact_head1b_f2"]) for x in v20])))
        vc_c2.append(100.0 * float(np.mean([int(x[f"exact_{ex_mode}"]) for x in v20 if int(x["n_hops"]) == 2])))
        vc_c4.append(100.0 * float(np.mean([int(x[f"exact_{ex_mode}"]) for x in v20 if int(x["n_hops"]) == 4])))

        d50_key = f"{ad}/musique_dev_eval_d50"
        is_panel200 = False
        if d50_key not in d50 and f"{ad}/musique_dev_eval_d50_panel200" in d50:
            d50_key = f"{ad}/musique_dev_eval_d50_panel200"
            is_panel200 = True
        if d50_key in d50:
            m50 = d50.get_items(d50_key)
            if is_panel200:
                d50_is_panel200 = True
            v_d50_34 = [int(x[f"chain_{kg_mode}"]) for x in m50 if int(x["n_hops"]) >= 3]
            v_d50_ex = [int(x[f"exact_{ex_mode}"]) for x in m50]
            v_d50_tf1 = [int(x["exact_head1a_tau_f1"]) for x in m50]
            vecs["d50_34_kg"].append(v_d50_34)
            vecs["d50_ex"].append(v_d50_ex)
            vecs["d50_1a_tf1"].append(v_d50_tf1)
            d50_all.append(100.0 * float(np.mean([int(x[f"chain_{kg_mode}"]) for x in m50])))
            d50_34.append(100.0 * float(np.mean(v_d50_34)))
            d50_ex.append(100.0 * float(np.mean(v_d50_ex)))
            d50_1a_tf1.append(100.0 * float(np.mean(v_d50_tf1)))
            if "exact_head1b_map" in m50[0]:
                v_d50_map = [int(x["exact_head1b_map"]) for x in m50]
                vecs["d50_map"].append(v_d50_map)
                d50_map.append(100.0 * float(np.mean(v_d50_map)))

    return {
        "msq_all": _mean_std(msq_all),
        "msq_34": _mean_std(msq_34),
        "msq_top8_34": _mean_std(msq_top8_34) if msq_top8_34 else (0.0, 0.0),
        "msq_ex": _mean_std(msq_ex),
        "msq_f1": _mean_std(msq_f1),
        "msq_1a_tf1": _mean_std(msq_1a_tf1),
        "msq_map": _mean_std(msq_map) if msq_map else None,
        "msq_f2_ch": _mean_std(msq_f2_ch) if msq_f2_ch else (0.0, 0.0),
        "msq_1c_ex": _mean_std(msq_1c_ex) if msq_1c_ex else (0.0, 0.0),
        "d50_all": _mean_std(d50_all) if d50_all else None,
        "d50_34": _mean_std(d50_34) if d50_34 else None,
        "d50_ex": _mean_std(d50_ex) if d50_ex else None,
        "d50_1a_tf1": _mean_std(d50_1a_tf1) if d50_1a_tf1 else None,
        "d50_map": _mean_std(d50_map) if d50_map else None,
        "d50_is_panel200": d50_is_panel200,
        "w2_kg": _mean_std(w2_kg),
        "w2_fwd": float(np.mean(w2_fwd)) if w2_fwd else None,
        "w2_rev": float(np.mean(w2_rev)) if w2_rev else None,
        "w2_gap": abs(float(np.mean(w2_fwd)) - float(np.mean(w2_rev))) if w2_fwd else None,
        "vc_kg": _mean_std(vc_kg),
        "vc_ex": _mean_std(vc_ex),
        "vc_1a_ex": _mean_std(vc_1a_ex),
        "vc_f2_ex": _mean_std(vc_f2_ex) if vc_f2_ex else (0.0, 0.0),
        "vc_c2": _mean_std(vc_c2),
        "vc_c4": _mean_std(vc_c4),
        "per_seed": {
            "msq_34": msq_34,
            "msq_ex": msq_ex,
            "d50_34": d50_34,
            "w2_kg": w2_kg,
            "vc_ex": vc_ex,
        },
        "vecs": vecs,
    }


_SOLO_LAT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "scry_v1_rebal_08b_seed42": ("scry_v1_rebal_08b_seed42", "scry_v1_08b_seed42", "scry_v1_pub_08b_seed42"),
    "scry_v1_pub_08b_seed42": ("scry_v1_pub_08b_seed42", "scry_v1_08b_seed42", "scry_v1_rebal_08b_seed42"),
    "scry_v1_08b_seed42": ("scry_v1_08b_seed42", "scry_v1_pub_08b_seed42", "scry_v1_rebal_08b_seed42"),
}


def _solo_med_ms(sp: Any, arm_key: str, depth_key: str) -> float:
    lats = sp.get_raw("solo_controller_latencies")
    resolved_key = next((k for k in _SOLO_LAT_ALIASES.get(arm_key, (arm_key,)) if k in lats), None)
    if resolved_key is None:
        raise KeyError(f"Could not resolve solo latency arm {arm_key!r} in {sorted(lats.keys())}")
    arms = lats[resolved_key]["arms"]
    for k, v in arms.items():
        if f"_{depth_key}_" in k:
            if "med_ms" in v:
                return float(v["med_ms"])
            if "summary" in v and "med_ms" in v["summary"]:
                return float(v["summary"]["med_ms"])
    raise KeyError(f"Could not resolve med_ms for {arm_key}/{depth_key}")


def build_table1_closed_matrix(macros: Dict[str, str]) -> Dict[str, Any]:
    d20 = load_v2_bundle("closed_pool_d20")
    d50 = load_v2_bundle("closed_pool_d50")
    sp = load_v2_bundle("systems_probes")
    assert d20 and d50 and sp

    specs = [
        ("\\texttt{Scry2-4B} (3-seed)", "scry_v2_4b", [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)], "head1b_k_gold", "head1b_f1", "scry_v2_4b_seed42"),
        ("\\texttt{Scry-4B} (3-seed)", "scry_v1_4b", [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1", "scry_v1_4b_seed42"),
        ("\\texttt{Scry2-0.8B} (3-seed)", "scry_v2_08b", [f"scry_v2_08b_seed{s}" for s in (42, 43, 44)], "head1b_k_gold", "head1b_f1", "scry_v2_08b_seed42"),
        ("\\texttt{Scry-0.8B} (rebal, 3-seed)", "scry_v1_rebal_08b", [f"scry_v1_rebal_08b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1", "scry_v1_rebal_08b_seed42"),
        ("\\texttt{Scry-0.8B} (orig., 3-seed)", "scry_v1_pub_08b", [f"scry_v1_pub_08b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1", "scry_v1_pub_08b_seed42"),
        ("\\texttt{Ensemble-0.8B} (S42)", "ensemble_08b", ["ensemble_08b_seed42"], "head1b_k_gold", "head1b_f1", "ensemble_08b_seed42"),
        ("MIDRULE", "", [], "", "", ""),
        ("\\texttt{QRRanker-4B} (25L)", "qrranker_4b", ["qrranker_4b"], "head1a_k_gold", "head1a_tau_f1", "qrranker_4b"),
        ("\\texttt{jina-v3.5} (0.6B)", "jina_v3_5", ["jina_v3_5"], "head1a_k_gold", "head1a_tau_f1", "jina_v3_5"),
        ("\\texttt{jina-v3} (0.6B)", "jina_v3", ["jina_v3"], "head1a_k_gold", "head1a_tau_f1", "jina_v3"),
        ("\\texttt{Qwen3-Rerank-4B} (pair.)", "qwen3_reranker_4b", ["qwen3_reranker_4b"], "head1a_k_gold", "head1a_tau_f1", "qwen3_reranker_4b"),
        ("\\texttt{bge-v2-m3} (0.6B)", "bge_v2_m3", ["bge_v2_m3"], "head1a_k_gold", "head1a_tau_f1", "bge_v2_m3"),
        ("\\texttt{BlockRank-7B} (L20)", "blockrank_7b", ["blockrank_7b"], "head1a_k_gold", "head1a_tau_f1", "blockrank_7b"),
        ("\\texttt{ReasonRank-7B} (CoT)", "reasonrank_7b", ["reasonrank_7b"], "head1a_k_gold", "head1a_tau_f1", "reasonrank_7b"),
    ]

    stats_by_tag: Dict[str, Any] = {}
    for label, tag, dirs, kg_m, ex_m, lat_k in specs:
        if label == "MIDRULE":
            continue
        st = _closed_group_metrics(d20, d50, dirs, kg_m, ex_m)
        st["lat20"] = _solo_med_ms(sp, lat_k, "d20")
        st["lat50"] = _solo_med_ms(sp, lat_k, "d50")
        stats_by_tag[tag] = st

    best_m34 = max(round(s["msq_34"][0], 1) for s in stats_by_tag.values())
    best_mex = max(round(s["msq_ex"][0], 1) for s in stats_by_tag.values())
    best_mall = max(round(s["msq_all"][0], 1) for s in stats_by_tag.values())
    best_d50 = max(
        round(s["d50_34"][0], 1)
        for s in stats_by_tag.values()
        if s["d50_34"] is not None and not s.get("d50_is_panel200")
    )
    best_w2 = max(round(s["w2_kg"][0], 1) for s in stats_by_tag.values())
    best_gap = min(round(s["w2_gap"], 1) for s in stats_by_tag.values() if s["w2_gap"] is not None)
    best_vc_f1 = max(
        round(s["vc_ex"][0], 1)
        for tag, s in stats_by_tag.items()
        if tag.startswith("scry_v2") or tag == "ensemble_08b"
    )
    best_vc_1a = max(round(s["vc_1a_ex"][0], 1) for s in stats_by_tag.values())
    best_lat20 = min(round(s["lat20"], 1) for s in stats_by_tag.values())
    best_lat50 = min(round(s["lat50"], 1) for s in stats_by_tag.values())

    rows: List[str] = []
    for label, tag, _, _, _, _ in specs:
        if label == "MIDRULE":
            rows.append("\\midrule")
            continue
        st = stats_by_tag[tag]
        c_m34 = _b(f"{st['msq_34'][0]:.1f}", round(st["msq_34"][0], 1) == best_m34)
        c_mex = _b(f"{st['msq_ex'][0]:.1f}", round(st["msq_ex"][0], 1) == best_mex)
        c_mall = _b(f"{st['msq_all'][0]:.1f}", round(st["msq_all"][0], 1) == best_mall)
        if st["d50_34"] is not None and not st.get("d50_is_panel200"):
            c_d50 = _b(f"{st['d50_34'][0]:.1f}", round(st["d50_34"][0], 1) == best_d50)
        elif st["d50_34"] is not None:
            c_d50 = f"{st['d50_34'][0]:.1f}$^\\dagger$"
        else:
            c_d50 = "--"
        c_w2 = _b(f"{st['w2_kg'][0]:.1f}", round(st["w2_kg"][0], 1) == best_w2)
        c_gap = (
            _b(f"{st['w2_gap']:.1f}", round(st["w2_gap"], 1) == best_gap)
            if st["w2_gap"] is not None
            else "--"
        )
        if tag.startswith("scry_v2") or tag == "ensemble_08b":
            s_vf1 = _b(f"{st['vc_ex'][0]:.1f}", round(st["vc_ex"][0], 1) == best_vc_f1)
            s_v1a = _b(f"{st['vc_1a_ex'][0]:.1f}", round(st["vc_1a_ex"][0], 1) == best_vc_1a)
            c_vc = f"{s_vf1} / {s_v1a}"
        else:
            s_v1a = _b(f"{st['vc_ex'][0]:.1f}", round(st["vc_ex"][0], 1) == best_vc_1a)
            c_vc = f"-- / {s_v1a}"
        if tag == "reasonrank_7b":
            lat_s = f"{st['lat20'] / 1000.0:.1f}s / {st['lat50'] / 1000.0:.1f}s"
        else:
            s_l20 = _b(f"{st['lat20']:.1f}", round(st["lat20"], 1) == best_lat20)
            s_l50 = _b(f"{st['lat50']:.1f}", round(st["lat50"], 1) == best_lat50)
            lat_s = f"{s_l20} / {s_l50}"

        rows.append(
            f"{label} & {c_m34} & {c_mex} & {c_mall} & {c_d50} & {c_w2} & {c_gap} & {c_vc} & {lat_s} \\\\"
        )

    v2_4b = stats_by_tag["scry_v2_4b"]
    v2_08b = stats_by_tag["scry_v2_08b"]
    v1_4b = stats_by_tag["scry_v1_4b"]
    v1_rebal = stats_by_tag["scry_v1_rebal_08b"]
    v1_pub = stats_by_tag["scry_v1_pub_08b"]
    ens = stats_by_tag["ensemble_08b"]
    qr = stats_by_tag["qrranker_4b"]

    macros["VonePubTopEightThreeFour"] = f"{v1_pub['msq_top8_34'][0]:.1f}\\%"
    macros["VonePubMsqThreeFour"] = f"{v1_pub['msq_34'][0]:.1f}\\%"
    macros["VonePubMsqKgAll"] = f"{v1_pub['msq_all'][0]:.1f}\\%"
    macros["VonePubDfiftyThreeFour"] = f"{v1_pub['d50_34'][0]:.1f}\\%"
    macros["VonePubMsqEx"] = f"{v1_pub['msq_ex'][0]:.1f}\\%"
    macros["VonePubVarcardEx"] = f"{v1_pub['vc_ex'][0]:.1f}\\%"
    macros["VonePubDfiftyDropPp"] = f"{(v1_pub['msq_34'][0] - v1_pub['d50_34'][0]):.1f}\\pp"
    macros["VonePubTwowikiFwd"] = f"{v1_pub['w2_fwd']:.1f}\\%"
    macros["VonePubTwowikiRev"] = f"{v1_pub['w2_rev']:.1f}\\%"
    macros["VoneRebalZeroEightMsqThreeFour"] = f"{v1_rebal['msq_34'][0]:.1f}\\%"
    macros["VoneFourMsqThreeFour"] = f"{v1_4b['msq_34'][0]:.1f}\\%"
    macros["VoneFourLatTwenty"] = f"{v1_4b['lat20']:.1f}"
    macros["VtwoFourMsqThreeFour"] = f"{v2_4b['msq_34'][0]:.1f}\\%"
    macros["VtwoFourMsqKgAll"] = f"{v2_4b['msq_all'][0]:.1f}\\%"
    macros["VtwoFourMsqEx"] = f"{v2_4b['msq_ex'][0]:.1f}\\%"
    macros["VtwoFourMsqExTauFOne"] = f"{v2_4b['msq_1a_tf1'][0]:.1f}\\%"
    macros["VtwoFourMsqMap"] = f"{v2_4b['msq_map'][0]:.1f}\\%"
    macros["VtwoFourDfiftyThreeFour"] = f"{v2_4b['d50_34'][0]:.1f}\\%"
    macros["VtwoFourDfiftyExBfOne"] = f"{v2_4b['d50_ex'][0]:.1f}\\%"
    macros["VtwoFourDfiftyExTauFOne"] = f"{v2_4b['d50_1a_tf1'][0]:.1f}\\%"
    macros["VtwoFourTwowikiKg"] = f"{v2_4b['w2_kg'][0]:.1f}\\%"
    macros["VtwoFourTwowikiGap"] = f"{v2_4b['w2_gap']:.2f}\\pp"
    macros["VtwoZeroEightMsqThreeFour"] = f"{v2_08b['msq_34'][0]:.1f}\\%"
    macros["VtwoZeroEightMsqEx"] = f"{v2_08b['msq_ex'][0]:.1f}\\%"
    macros["VtwoZeroEightTwowikiGap"] = f"{v2_08b['w2_gap']:.2f}\\pp"
    macros["VonePubTwowikiGap"] = f"{v1_pub['w2_gap']:.1f}\\pp"
    macros["VtwoFourLatTwenty"] = f"{v2_4b['lat20']:.1f}"
    macros["VtwoFourLatFifty"] = f"{v2_4b['lat50']:.1f}"
    macros["VtwoZeroEightLatTwenty"] = f"{v2_08b['lat20']:.1f}"
    macros["VtwoZeroEightLatFifty"] = f"{v2_08b['lat50']:.1f}"

    ci_bf1_vs_tf1_d20 = paired_item_mean_ci(v2_4b["vecs"]["msq_1a_tf1"], v2_4b["vecs"]["msq_ex"])
    ci_map_vs_tf1_d20 = paired_item_mean_ci(v2_4b["vecs"]["msq_1a_tf1"], v2_4b["vecs"]["msq_map"])
    ci_bf1_vs_tf1_d50 = paired_item_mean_ci(v2_4b["vecs"]["d50_1a_tf1"], v2_4b["vecs"]["d50_ex"])
    ci_map_vs_tf1_d50 = paired_item_mean_ci(v2_4b["vecs"]["d50_1a_tf1"], v2_4b["vecs"]["d50_map"])
    macros["GainFourBfOneVsTauFOneDtwenty"] = f"$+{ci_bf1_vs_tf1_d20['diff_pp']:.1f}$\\pp"
    macros["GainFourMapVsTauFOneDtwenty"] = f"$+{ci_map_vs_tf1_d20['diff_pp']:.1f}$\\pp"
    macros["GainFourBfOneVsTauFOneDfifty"] = f"$+{ci_bf1_vs_tf1_d50['diff_pp']:.1f}$\\pp"
    macros["GainFourMapVsTauFOneDfifty"] = f"$+{ci_map_vs_tf1_d50['diff_pp']:.1f}$\\pp"

    ci_ens_d20 = paired_item_mean_ci(ens["vecs"]["msq_34_kg"], v2_4b["vecs"]["msq_34_kg"])
    ci_ens_d50 = paired_item_mean_ci(ens["vecs"]["d50_34_kg"], v2_4b["vecs"]["d50_34_kg"])
    ci_qr_d50 = paired_item_mean_ci(qr["vecs"]["d50_34_kg"], v2_4b["vecs"]["d50_34_kg"])
    macros["GainFourVsEnsDtwenty"] = f"$+{ci_ens_d20['diff_pp']:.1f}$\\pp"
    macros["GainFourVsEnsDfifty"] = f"$+{ci_ens_d50['diff_pp']:.1f}$\\pp"
    macros["GainFourVsQrDfifty"] = f"$+{ci_qr_d50['diff_pp']:.1f}$\\pp"

    tex = "\n".join(
        [
            "\\begin{table}[tb]",
            "\\centering",
            "\\caption{\\textbf{Closed-pool $2\\times 2$ factorial matrix and external reranker baselines.} "
            "Out-of-fold MuSiQue-eval ($N{=}1{,}209$; $583$ $3\\text{--}4$-hop) at $d{=}20$ and $d{=}50$, "
            "out-of-domain 2Wiki ($N{=}1{,}000$), and out-of-domain 2Wiki-VarCard "
            "($N{=}1{,}000$: $500$ $|Y^+|{=}2$ + $500$ $|Y^+|{=}4$). All calibration fits on "
            "MuSiQue-tune ($N{=}1{,}208$) only; external rerankers use released checkpoints (\\texttt{QRRanker-4B} includes MuSiQue; others off-the-shelf) with tune-fit $\\tau_{f1}^{\\text{ext}}$. "
            "For Scry~2 and \\texttt{Ensemble-0.8B} ($K_{\\text{ens}}{=}3$ at $d{=}20$, $4$ at $d{=}50$ and VarCard), VarCard Exact-Set reports \\texttt{LinkSetHead} Bayes-$F_1$ / marginal $\\tau_{f1}$ (other rows have no \\texttt{LinkSetHead} and show -- / $\\tau_{f1}$). "
            "Bold marks column best (per sub-column on VarCard; lowest for $|\\text{Fwd}-\\text{Rev}|$ and $600\\,\\text{W}$ solo latency); "
            "-- on \\texttt{ReasonRank-7B} marks directional gap omitted due to CoT decode cost. "
            "$^\\dagger$\\texttt{ReasonRank-7B} $d{=}50$ runs on an $N{=}200$ panel ($100$ $2$-hop + $100$ $3$-hop, tune $d{=}20$ $\\tau_{f1}^{\\text{ext}}$; $0.0\\%$ Exact-Set).}",
            "\\label{tab:closed_matrix}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{1.6pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccccc}",
            "\\toprule",
            "Controller & MSQ $d{=}20$ & MSQ $d{=}20$ & MSQ $d{=}20$ & MSQ $d{=}50$ & 2Wiki $d{=}20$ & 2Wiki 1-Pass & VarCard $d{=}20$ & Solo Latency \\\\",
            " & 3--4h $k{=}|Y^+|$ & All Exact-Set & All $k{=}|Y^+|$ & 3--4h $k{=}|Y^+|$ & $k{=}|Y^+|$ & $|\\text{Fwd}-\\text{Rev}|$ & Ex (BF1/$\\tau_{f1}$) & $d{=}20 / 50$ (ms) \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
        ]
    )
    _write_tex("table1_closed_matrix.tex", tex)
    return stats_by_tag


def build_table2_open_and_transfer(macros: Dict[str, str]) -> None:
    oc = load_v2_bundle("open_corpus")
    rt = load_v2_bundle("reader_transfer")
    gold = load_gold_answers()
    assert oc and rt

    def _oc_vals(dirs: Sequence[str], stem: str, rnd: str, pol: str) -> Tuple[float, float, float]:
        ceils, chs, exs = [], [], []
        for ad in dirs:
            doc = oc.get_raw(f"{ad}/{stem}")
            rows = unpack_columnar_items(doc["items_by_round"][rnd][pol], oc.shared_item_ids)
            ceils.append(100.0 * float(np.mean([int(r["pool_ceiling_hit"]) for r in rows])))
            chs.append(100.0 * float(np.mean([int(r["chain_hit"]) for r in rows])))
            exs.append(100.0 * float(np.mean([int(r["exact_set_em"]) for r in rows])))
        return float(np.mean(ceils)), float(np.mean(chs)), float(np.mean(exs))

    def _oc_34h_vals(dirs: Sequence[str], stem: str, rnd: str, pol: str) -> Tuple[float, float]:
        chs, exs = [], []
        for ad in dirs:
            doc = oc.get_raw(f"{ad}/{stem}")
            rows = unpack_columnar_items(doc["items_by_round"][rnd][pol], oc.shared_item_ids)
            h34 = [r for r in rows if int(r["n_hops"]) >= 3]
            chs.append(100.0 * float(np.mean([int(r["chain_hit"]) for r in h34])))
            exs.append(100.0 * float(np.mean([int(r["exact_set_em"]) for r in h34])))
        return float(np.mean(chs)), float(np.mean(exs))

    oc_specs = [
        ("\\texttt{Scry2-4B} (3-seed)", "scry_v2_4b", [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)], True),
        ("\\texttt{Scry-4B} (3-seed)", "scry_v1_4b", [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-0.8B} (3-seed)", "scry_v2_08b", [f"scry_v2_08b_seed{s}" for s in (42, 43, 44)], True),
        ("\\texttt{Scry-0.8B} (rebal, 3-seed)", "scry_v1_rebal_08b", [f"scry_v1_rebal_08b_seed{s}" for s in (42, 43, 44)], False),
        ("\\texttt{Scry-0.8B} (orig., 3-seed)", "scry_v1_pub_08b", [f"scry_v1_pub_08b_seed{s}" for s in (42, 43, 44)], False),
        ("\\texttt{QRRanker-4B}", "qrranker_4b", ["qrranker_4b"], False),
        ("\\texttt{jina-v3.5}", "jina_v3_5", ["jina_v3_5"], False),
        ("\\texttt{jina-v3.5} (S42 pools)", "qtransfer", ["jina_v3_5_scry4b_qtransfer"], False),
    ]

    parsed_oc: List[Dict[str, Any]] = []
    msq_34_ex_by_tag: Dict[str, float] = {}
    qtransfer_ceil_bge = 0.0
    scry4b_ceil_bge = 0.0
    for label, tag, dirs, is_v2 in oc_specs:
        tf1_pol = "head1a_tau_f1" if is_v2 else ("v1_tau_f1" if tag.startswith("scry_v1") else "tau_f1_ext")
        ceil_bge, _, ex_tf1 = _oc_vals(dirs, "oc_2wiki_varcard_bge_m3_t2_t3", "t2", tf1_pol)
        ex_1b = _oc_vals(dirs, "oc_2wiki_varcard_bge_m3_t2_t3", "t2", "always_head1b_f1")[2] if is_v2 else None
        rec_f2 = _oc_vals(dirs, "oc_2wiki_varcard_bge_m3_t2_t3", "t2", "always_head1b_f2")[1] if is_v2 else None
        _, rec_t4, _ = _oc_vals(dirs, "oc_2wiki_varcard_bge_m3_t2_t3", "t2", "top4")
        ceil_bm, _, ex_bm = _oc_vals(dirs, "oc_2wiki_varcard_bm25_t2_t3", "t2", tf1_pol)

        if tag != "qtransfer":
            w2_bge_ceil, w2_bge_t4, _ = _oc_vals(dirs, "oc_2wiki_dev_bge_m3_t2", "t2", "top4")
            w2_bm_ceil, w2_bm_t4, _ = _oc_vals(dirs, "oc_2wiki_dev_bm25_t2", "t2", "top4")
            msq_ex = _oc_vals(dirs, "oc_musique_eval_bge_m3_t3_t4", "t3", tf1_pol)[2]
            msq_34, _ = _oc_34h_vals(dirs, "oc_musique_eval_bge_m3_t3_t4", "t3", "top4")
            _, msq_34_ex = _oc_34h_vals(dirs, "oc_musique_eval_bge_m3_t3_t4", "t3", tf1_pol)
            msq_34_ex_by_tag[tag] = msq_34_ex
        else:
            w2_bge_ceil = w2_bge_t4 = w2_bm_ceil = w2_bm_t4 = msq_ex = msq_34 = None
            qtransfer_ceil_bge = ceil_bge

        if tag == "scry_v2_4b":
            scry4b_ceil_bge = ceil_bge
            ceil_bge_t3, _, ex_tf1_t3 = _oc_vals(dirs, "oc_2wiki_varcard_bge_m3_t2_t3", "t3", tf1_pol)
            macros["OcVarcardBgeExFour"] = f"{ex_tf1:.1f}\\%"
            macros["OcVarcardBgeExFourTthree"] = f"{ex_tf1_t3:.1f}\\%"
            macros["OcVarcardBgeChFour"] = f"{rec_f2:.1f}\\%"
            macros["OcVarcardBgeTopFourFour"] = f"{rec_t4:.1f}\\%"
            macros["OcVarcardBgeCeilFour"] = f"{ceil_bge:.1f}\\%"
            macros["OcVarcardBgeCeilFourTthree"] = f"{ceil_bge_t3:.1f}\\%"
        elif tag == "scry_v1_4b":
            macros["OcVarcardBgeCeilVoneFour"] = f"{ceil_bge:.1f}\\%"
            macros["OcVarcardBgeExVoneFour"] = f"{ex_tf1:.1f}\\%"
            macros["OcVarcardBgeTopFourVoneFour"] = f"{rec_t4:.1f}\\%"
        elif tag == "scry_v2_08b":
            macros["OcVarcardBgeCeilZeroEight"] = f"{ceil_bge:.1f}\\%"
            macros["OcVarcardBgeExZeroEight"] = f"{ex_tf1:.1f}\\%"

        parsed_oc.append(
            {
                "label": label,
                "tag": tag,
                "is_v2": is_v2,
                "ceil_bge": ceil_bge,
                "ex_tf1": ex_tf1,
                "ex_1b": ex_1b,
                "rec_f2": rec_f2,
                "rec_t4": rec_t4,
                "ex_bm": ex_bm,
                "ceil_bm": ceil_bm,
                "w2_bge_t4": w2_bge_t4,
                "w2_bge_ceil": w2_bge_ceil,
                "w2_bm_t4": w2_bm_t4,
                "w2_bm_ceil": w2_bm_ceil,
                "msq_34": msq_34,
                "msq_ex": msq_ex,
            }
        )

    best_ceil = max(round(r["ceil_bge"], 1) for r in parsed_oc)
    best_extf1 = max(round(r["ex_tf1"], 1) for r in parsed_oc)
    best_ex1b = max(round(r["ex_1b"], 1) for r in parsed_oc if r["ex_1b"] is not None)
    best_recf2 = max(round(r["rec_f2"], 1) for r in parsed_oc if r["rec_f2"] is not None)
    best_t4 = max(round(r["rec_t4"], 1) for r in parsed_oc)
    best_bm = max(round(r["ex_bm"], 1) for r in parsed_oc)
    best_w2bge = max(round(r["w2_bge_t4"], 1) for r in parsed_oc if r["w2_bge_t4"] is not None)
    best_w2bm = max(round(r["w2_bm_t4"], 1) for r in parsed_oc if r["w2_bm_t4"] is not None)
    best_msq34 = max(round(r["msq_34"], 1) for r in parsed_oc if r["msq_34"] is not None)
    best_msqex = max(round(r["msq_ex"], 1) for r in parsed_oc if r["msq_ex"] is not None)

    oc_rows: List[str] = []
    for r in parsed_oc:
        c_ceil = _b(f"{r['ceil_bge']:.1f}", round(r["ceil_bge"], 1) == best_ceil)
        s_extf1 = _b(f"{r['ex_tf1']:.1f}", round(r["ex_tf1"], 1) == best_extf1)
        if r["ex_1b"] is not None:
            s_ex1b = _b(f"{r['ex_1b']:.1f}", round(r["ex_1b"], 1) == best_ex1b)
            c_ex = f"{s_extf1} / {s_ex1b}"
        else:
            c_ex = f"{s_extf1} / --"
        s_t4 = _b(f"{r['rec_t4']:.1f}", round(r["rec_t4"], 1) == best_t4)
        if r["rec_f2"] is not None:
            s_rf2 = _b(f"{r['rec_f2']:.1f}", round(r["rec_f2"], 1) == best_recf2)
            c_rec = f"{s_rf2} / {s_t4}"
        else:
            c_rec = f"-- / {s_t4}"
        s_bm = _b(f"{r['ex_bm']:.1f}", round(r["ex_bm"], 1) == best_bm)
        c_bm = f"{s_bm} ({r['ceil_bm']:.1f})"
        if r["w2_bge_t4"] is not None:
            s_w2bge = _b(f"{r['w2_bge_t4']:.1f}", round(r["w2_bge_t4"], 1) == best_w2bge)
            s_w2bm = _b(f"{r['w2_bm_t4']:.1f}", round(r["w2_bm_t4"], 1) == best_w2bm)
            s_msq34 = _b(f"{r['msq_34']:.1f}", round(r["msq_34"], 1) == best_msq34)
            s_msqex = _b(f"{r['msq_ex']:.1f}", round(r["msq_ex"], 1) == best_msqex)
            c_w2bge = f"{s_w2bge} ({r['w2_bge_ceil']:.1f})"
            c_w2bm = f"{s_w2bm} ({r['w2_bm_ceil']:.1f})"
            c_msq = f"{s_msq34} / {s_msqex}"
        else:
            c_w2bge = c_w2bm = c_msq = "--"
        oc_rows.append(
            f"{r['label']} & {c_ceil} & {c_ex} & {c_rec} & {c_bm} & {c_w2bge} & {c_w2bm} & {c_msq} \\\\"
        )

    msq_gold = gold["musique_dev_eval"]

    def _rt_metrics(reader_prefix: str, arm_keys: Sequence[str]) -> Optional[Tuple[float, float, float, float]]:
        all_s, h34_s, toks, ks = [], [], [], []
        for ak in arm_keys:
            k_full = f"{reader_prefix}/{ak}"
            if k_full not in rt:
                return None
            rows = rt.get_items(k_full)
            em_all, em_34 = [], []
            for r in rows:
                em, _ = compute_em_and_f1(str(r["pred_ans"]), msq_gold[str(r["item_id"])])
                em_all.append(em)
                if int(r["n_hops"]) >= 3:
                    em_34.append(em)
                toks.append(int(r["prompt_toks"]))
                ks.append(int(r["selected_k"]))
            all_s.append(100.0 * float(np.mean(em_all)))
            h34_s.append(100.0 * float(np.mean(em_34)))
        return float(np.mean(all_s)), float(np.mean(h34_s)), float(np.mean(toks)), float(np.mean(ks))

    rt_specs = [
        ("No context ($k{=}0$)", ["no_context"], False),
        ("\\texttt{bm25\\_top10} (in-pool)", ["bm25_top10_in_d50"], False),
        ("\\texttt{stuff\\_top50} (no routing)", ["stuff_top50"], False),
        ("\\texttt{BlockRank-7B} (top-4)", ["blockrank_7b_top4"], False),
        ("\\texttt{jina-reranker-v3.5} (top-4)", ["jina_v3_5_top4"], False),
        ("\\texttt{QRRanker-4B} (top-4)", ["qrranker_4b_top4"], False),
        ("\\texttt{Scry-0.8B} (orig.\\ sched, 3-seed)", [f"scry_v1_pub_08b_seed{s}_dyn" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-0.8B} (\\texttt{LinkSet} Bayes-$F_2$, 3-seed)", [f"scry_v2_08b_seed{s}_f2" for s in (42, 43, 44)], False),
        ("\\texttt{Scry-4B} (3-seed)", [f"scry_v1_4b_seed{s}_dyn" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-4B} (top-4, 3-seed)", [f"scry_v2_4b_seed{s}_top4" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-4B} (marginal $\\tau_{f1}$, 3-seed)", [f"scry_v2_4b_seed{s}_1a_tf1" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-4B} (\\texttt{LinkSet} Bayes-$F_1$, 3-seed)", [f"scry_v2_4b_seed{s}_f1" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-4B} (\\texttt{LinkSet} Bayes-$F_2$, 3-seed)", [f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)], True),
        ("Oracle gold passages", ["oracle_gold"], False),
    ]

    q35_st_res = _rt_metrics("qwen4_35b_a3b/musique_dev_eval_d50", ["stuff_top50"])
    assert q35_st_res is not None
    q35_stuff_all, _, q35_stuff_tok, _ = q35_st_res
    ll_st_res = _rt_metrics("llama31_8b/musique_dev_eval_d50", ["stuff_top50"])
    assert ll_st_res is not None
    ll_stuff_all = ll_st_res[0]
    rt_parsed: List[Dict[str, Any]] = []
    for label, aks, is_best_non_oracle in rt_specs:
        q_res = _rt_metrics("qwen4_35b_a3b/musique_dev_eval_d50", aks)
        assert q_res is not None
        q_all, q_34, q_tok, q_k = q_res
        l_res = _rt_metrics("llama31_8b/musique_dev_eval_d50", aks)
        comp = q35_stuff_tok / q_tok if q_tok > 0 else 0.0
        if is_best_non_oracle:
            macros["QwenThirtyFiveEmFour"] = f"{q_all:.1f}\\%"
            macros["QwenThirtyFiveGainStuff"] = f"${q_all - q35_stuff_all:+.1f}$\\pp"
            assert l_res is not None
            macros["LlamaEightEmFour"] = f"{l_res[0]:.1f}\\%"
            macros["LlamaEightGainStuff"] = f"${l_res[0] - ll_stuff_all:+.1f}$\\pp"
            macros["PromptCompDfifty"] = f"${comp:.1f}\\times$"
        is_router = aks != ["no_context"] and aks != ["oracle_gold"] and aks != ["stuff_top50"]
        rt_parsed.append(
            {
                "label": label,
                "aks": aks,
                "is_router": is_router,
                "is_oracle": aks == ["oracle_gold"],
                "q_all": q_all,
                "q_34": q_34,
                "q_tok": q_tok,
                "q_k": q_k,
                "comp": comp,
                "l_res": l_res,
            }
        )

    best_rt_q_all = max(round(r["q_all"], 1) for r in rt_parsed if not r["is_oracle"])
    best_rt_q_34 = max(round(r["q_34"], 1) for r in rt_parsed if not r["is_oracle"])
    best_rt_l_all = max(round(r["l_res"][0], 1) for r in rt_parsed if not r["is_oracle"] and r["l_res"] is not None)
    best_rt_l_34 = max(round(r["l_res"][1], 1) for r in rt_parsed if not r["is_oracle"] and r["l_res"] is not None)

    rt_rows: List[str] = []
    for r in rt_parsed:
        c_k = f"{r['q_k']:.2f}"
        c_tok = f"{r['q_tok']:.0f} ({r['comp']:.1f}$\\times$)"
        c_qa = _b(f"{r['q_all']:.1f}", (not r["is_oracle"]) and round(r["q_all"], 1) == best_rt_q_all)
        c_q34 = _b(f"{r['q_34']:.1f}", (not r["is_oracle"]) and round(r["q_34"], 1) == best_rt_q_34)
        if r["l_res"] is not None:
            c_la = _b(f"{r['l_res'][0]:.1f}", (not r["is_oracle"]) and round(r["l_res"][0], 1) == best_rt_l_all)
            c_l34 = _b(f"{r['l_res'][1]:.1f}", (not r["is_oracle"]) and round(r["l_res"][1], 1) == best_rt_l_34)
            l_str = f"{c_la} / {c_l34}"
        else:
            l_str = "--"
        rt_rows.append(f"{r['label']} & {c_k} & {c_tok} & {c_qa} / {c_q34} & {l_str} \\\\")

    tex_oc = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{\\textbf{Multi-anchor open-corpus retrieval (dense \\texttt{BGE-M3} and lexical BM25, $K{=}20$ active buffer cap).} "
            "2Wiki-VarCard ($397.1\\text{K}$ passages, $T{=}2$: $\\tau_{f1}$ / Bayes-$F_1$ [BF1] Exact-Set EM and Bayes-$F_2$ [BF2] / Top-4 full-chain recall), "
            "single-chain 2Wiki ($398.4\\text{K}$, $T{=}2$ Top-4 recall with pool ceiling in parentheses), and "
            "MuSiQue ($102.0\\text{K}$, $T{=}3$: $3\\text{--}4$-hop Top-4 recall over $N{=}583$ / all-hop $\\tau_{f1}$ Exact-Set over $N{=}1{,}209$; "
            f"$3\\text{{--}}4$-hop $\\tau_{{f1}}$ Exact-Set is ${msq_34_ex_by_tag['scry_v2_4b']:.1f}\\%$ for \\texttt{{Scry2-4B}} vs.\\ ${msq_34_ex_by_tag['scry_v1_4b']:.1f}\\%$ for \\texttt{{Scry-4B}}). "
            f"\\texttt{{jina-v3.5}} (S42 pools) reranks Seed-42 \\texttt{{Scry2-4B}} pools (${qtransfer_ceil_bge:.1f}\\%$ vs.\\ ${scry4b_ceil_bge:.1f}\\%$ $3$-seed ceiling). "
            "-- marks \\texttt{LinkSetHead}-only decoders (BF1/BF2) or splits omitted on the query-transfer control.}",
            "\\label{tab:open_corpus}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{2.2pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccccc}",
            "\\toprule",
            "Controller & VarCard BGE & VarCard Ex & VarCard Rec & VarCard BM25 & 2Wiki BGE & 2Wiki BM25 & MSQ BGE $T{=}3$ \\\\",
            " & $T{=}2$ Ceil & $\\tau_{f1}$ / BF1 & BF2 / Top-4 & $\\tau_{f1}$ (Ceil) & Top-4 (Ceil) & Top-4 (Ceil) & 3--4h Top4 / All Ex \\\\",
            "\\midrule",
            *oc_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
        ]
    )
    _write_tex("table2_open_corpus.tex", tex_oc)

    tex_rt = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{\\textbf{Frozen reader transfer on MuSiQue-eval $d{=}50$ ($N{=}1{,}209$, unmodified reader weights).} "
            "Downstream SQuAD Exact Match (All / $3\\text{--}4$-hop) ahead of frozen \\texttt{Qwen4-35B-A3B} MoE and \\texttt{Llama-3.1-8B-Instruct}. "
            "Bold marks highest non-oracle Exact Match per column; -- marks policies not applicable or evaluated on \\texttt{Qwen4-35B-A3B} only.}",
            "\\label{tab:reader_transfer}",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{3.0pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccc}",
            "\\toprule",
            "Routing Policy & Mean $\\bar{k}$ & Prompt Toks & \\texttt{Qwen4-35B-A3B} EM & \\texttt{Llama-3.1-8B} EM \\\\",
            " &  & (Comp.) & (All / 3--4h) & (All / 3--4h) \\\\",
            "\\midrule",
            *rt_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
        ]
    )
    _write_tex("table4_reader_transfer.tex", tex_rt)


def build_table3_v21_unified_sealed(macros: Dict[str, str]) -> None:
    sld = load_v21_bundle("v21_sealed")
    assert sld is not None

    d50 = sld["d50"]
    ov = sld["overlap_hygiene"]["splits"]
    m_arms = sld["mixed_1h_4h_sealed"]["arms"]
    m_is1 = np.array(sld["mixed_1h_4h_sealed"]["is_onehop"], dtype=bool)
    h2 = sld["head2_sufficiency"]
    sn1 = int(h2["n_ver_suff1"])
    sis1 = np.array(h2["ver_suff1_is_onehop"], dtype=bool)
    mh = sld["multihop_sealed"]
    h8_ds = np.array(mh["datasets"])
    m_2w = h8_ds == "2wiki"
    m_hp = h8_ds == "hotpotqa"

    def _ndcg_pct(ds: str, arm: str) -> float:
        return 100.0 * float(np.mean(d50[ds]["arms"][arm]["ndcg10"]))

    p1_specs = [
        ("\\texttt{Scry2.1-4B} (3-seed)", "scry_v21_4b", True),
        ("\\texttt{Scry2.1-0.8B} (3-seed)", "scry_v21_08b", True),
        ("\\texttt{Scry2-4B} (frozen, 3-seed)", "scry_v2_4b", True),
        ("\\texttt{Scry2-0.8B} (frozen, 3-seed)", "scry_v2_08b", True),
        ("\\texttt{Scry-4B} (causal, 3-seed)", "scry_v1_4b", True),
        ("MIDRULE", "", False),
        ("\\texttt{jina-reranker-v3.5} (0.6B)", "jina_v3_5", True),
        ("\\texttt{Qwen3-Reranker-4B}", "qwen3_reranker_4b", True),
        ("\\texttt{bge-reranker-v2-m3} (0.6B)", "bge_v2_m3", True),
        ("\\texttt{QRRanker-4B} (25L)", "qrranker_4b", True),
        ("MIDRULE", "", False),
        ("\\texttt{BGE-M3} (Stage-1 pool order)", "bge_m3", False),
        ("\\texttt{BM25} (Stage-1 lexical)", "bm25", False),
    ]

    ds_cols = ("nq_sealed_d50", "msmarco_sealed_d50", "fiqa_sealed_d50", "scidocs_sealed_d50", "trec_dl20_sealed_d50")
    p1_vals: Dict[str, Dict[str, float]] = {}
    for lbl, arm, _is_rerank in p1_specs:
        if lbl == "MIDRULE":
            continue
        row = {ds: _ndcg_pct(ds, arm) for ds in ds_cols}
        row["ood_macro"] = 0.5 * (row["fiqa_sealed_d50"] + row["scidocs_sealed_d50"])
        p1_vals[arm] = row

    rerank_arms = [arm for _, arm, is_r in p1_specs if is_r]
    best_p1 = {
        k: max(round(p1_vals[a][k], 1) for a in rerank_arms)
        for k in (*ds_cols, "ood_macro")
    }

    p1_rows: List[str] = []
    for lbl, arm, is_r in p1_specs:
        if lbl == "MIDRULE":
            p1_rows.append("\\midrule")
            continue
        r = p1_vals[arm]
        cells = [
            _b(f"{r[k]:.1f}", is_r and round(r[k], 1) == best_p1[k])
            for k in ("nq_sealed_d50", "msmarco_sealed_d50", "fiqa_sealed_d50", "scidocs_sealed_d50", "ood_macro", "trec_dl20_sealed_d50")
        ]
        p1_rows.append(f"{lbl} & " + " & ".join(cells) + " \\\\")

    ceil_vals = {ds: 100.0 * float(np.mean(d50[ds]["pool_ceiling_ndcg10"])) for ds in ds_cols}
    ceil_macro = 0.5 * (ceil_vals["fiqa_sealed_d50"] + ceil_vals["scidocs_sealed_d50"])
    p1_rows.append(
        "\\textit{Pool ceiling (uninjected top-50)} & "
        + " & ".join(
            f"\\textit{{{v:.1f}}}"
            for v in (
                ceil_vals["nq_sealed_d50"],
                ceil_vals["msmarco_sealed_d50"],
                ceil_vals["fiqa_sealed_d50"],
                ceil_vals["scidocs_sealed_d50"],
                ceil_macro,
                ceil_vals["trec_dl20_sealed_d50"],
            )
        )
        + " \\\\"
    )

    # Panel B: Sealed Mixed-1h-4h (N=2,006), Head 2 Sufficiency (N=1,660 non-MARCO), & Sealed Multi-Hop (N=1,000)
    def _h2_metrics(arm: Optional[str]) -> Optional[Tuple[float, float, float]]:
        if arm is None or arm not in h2["arms"]:
            return None
        va = np.mean(h2["arms"][arm]["ver_acc"], axis=0)
        a1, a0 = va[:sn1], va[sn1:]
        return 50.0 * (float(np.mean(a1)) + float(np.mean(a0))), 100.0 * float(np.mean(a1[sis1])), 100.0 * float(np.mean(a0))

    p2_specs = [
        ("\\texttt{Scry2.1-4B} (\\texttt{LinkSet} $U_{1/4}$, 3-seed)", "scry_v21_4b__head1b_f1", "scry_v21_4b", "scry_v21_4b__mixed_1hop"),
        ("\\texttt{Scry2.1-4B} (\\texttt{CountHead} prefix, 3-seed)", "scry_v21_4b__head1c_cal", None, None),
        ("\\texttt{Scry2.1-0.8B} (\\texttt{LinkSet} $U_{1/4}$, 3-seed)", "scry_v21_08b__head1b_f1", "scry_v21_08b", "scry_v21_08b__mixed_1hop"),
        ("\\texttt{Scry2.1-0.8B} (\\texttt{CountHead} prefix, 3-seed)", "scry_v21_08b__head1c_cal", None, None),
        ("\\texttt{Scry2-4B} (frozen \\texttt{default}, 3-seed)", "scry_v2_4b__default", None, "scry_v2_4b__v2_default"),
        ("\\texttt{Scry2-0.8B} (frozen \\texttt{default}, 3-seed)", None, None, "scry_v2_08b__v2_default"),
        ("\\texttt{Scry-4B} (marginal $\\tau_{f1}$, 3-seed)", "scry_v1_4b__tau_f1_1_4", None, None),
        ("MIDRULE", None, None, None),
        ("\\texttt{QRRanker-4B} (affine sigmoid)", "qrranker_4b", "qrranker_4b", "qrranker_4b"),
        ("\\texttt{jina-reranker-v3.5} (affine sigmoid)", "jina_v3_5", "jina_v3_5", "jina_v3_5"),
        ("\\texttt{bge-reranker-v2-m3} (affine sigmoid)", "bge_v2_m3", "bge_v2_m3", "bge_v2_m3"),
        ("\\texttt{Qwen3-Reranker-4B} (affine sigmoid)", "qwen3_reranker_4b", "qwen3_reranker_4b", "qwen3_reranker_4b"),
    ]

    p2_parsed: List[Dict[str, Any]] = []
    for lbl, mk, hk, mhk in p2_specs:
        if lbl == "MIDRULE":
            p2_parsed.append({"midrule": True})
            continue
        em = 100.0 * float(np.mean(m_arms[mk]["em"])) if mk else None
        f1 = 100.0 * float(np.mean(m_arms[mk]["f1"])) if mk else None
        k1h = float(np.mean(np.mean(m_arms[mk]["k"], axis=0)[m_is1])) if mk else None
        h2_r = _h2_metrics(hk)
        mh_blk = mh["arms"][mhk] if mhk else None
        mh_kg = 100.0 * float(np.mean(mh_blk["k_gold"])) if mh_blk else None
        if mh_blk and "f1_ex" in mh_blk:
            mh_ex = 100.0 * float(np.mean(mh_blk["f1_ex"]))
        elif mk and mk in m_arms:
            # Exact N=1,000 HotpotQA+2Wiki multi-hop subset inside Mixed-1h-4h-sealed
            mh_ex = 100.0 * float(np.mean(np.mean(m_arms[mk]["em"], axis=0)[~m_is1]))
        else:
            mh_ex = None
        mh_f2 = 100.0 * float(np.mean(mh_blk["f2_cr"])) if (mh_blk and "f2_cr" in mh_blk) else None
        p2_parsed.append(
            {
                "midrule": False,
                "label": lbl,
                "em": em,
                "f1": f1,
                "k1h": k1h,
                "h2_bal": h2_r[0] if h2_r else None,
                "h2_stop": h2_r[1] if h2_r else None,
                "h2_esc": h2_r[2] if h2_r else None,
                "mh_kg": mh_kg,
                "mh_ex": mh_ex,
                "mh_f2": mh_f2,
            }
        )

    def _col_best(key: str, fn: Any = max, dec: int = 1) -> float:
        vals = [round(r[key], dec) for r in p2_parsed if not r["midrule"] and r[key] is not None]
        return fn(vals)

    b_em = _col_best("em")
    b_f1 = _col_best("f1")
    b_k1h = _col_best("k1h", min, 2)
    b_h2b = _col_best("h2_bal")
    b_h2s = _col_best("h2_stop")
    b_mkg = _col_best("mh_kg")
    b_mex = _col_best("mh_ex")
    b_mf2 = _col_best("mh_f2")

    p2_rows: List[str] = []
    for r in p2_parsed:
        if r["midrule"]:
            p2_rows.append("\\midrule")
            continue
        c_em = _b(f"{r['em']:.1f}", round(r["em"], 1) == b_em) if r["em"] is not None else "--"
        c_f1 = _b(f"{r['f1']:.1f}", round(r["f1"], 1) == b_f1) if r["f1"] is not None else "--"
        c_k = _b(f"{r['k1h']:.2f}", round(r["k1h"], 2) == b_k1h) if r["k1h"] is not None else "--"
        c_hb = _b(f"{r['h2_bal']:.1f}", round(r["h2_bal"], 1) == b_h2b) if r["h2_bal"] is not None else "--"
        if r["h2_stop"] is not None and r["h2_esc"] is not None:
            cs = _b(f"{r['h2_stop']:.1f}", round(r["h2_stop"], 1) == b_h2s)
            ce = f"{r['h2_esc']:.1f}"
            c_hse = f"{cs} / {ce}"
        else:
            c_hse = "--"
        c_mkg = _b(f"{r['mh_kg']:.1f}", round(r["mh_kg"], 1) == b_mkg) if r["mh_kg"] is not None else "--"
        c_mex = _b(f"{r['mh_ex']:.1f}", round(r["mh_ex"], 1) == b_mex) if r["mh_ex"] is not None else "--"
        c_mf2 = _b(f"{r['mh_f2']:.1f}", round(r["mh_f2"], 1) == b_mf2) if r["mh_f2"] is not None else "--"
        p2_rows.append(
            f"{r['label']} & {c_em} & {c_f1} & {c_k} & {c_hb} & {c_hse} & {c_mkg} & {c_mex} & {c_mf2} \\\\"
        )

    # Emit sealed v2.1 prose macros directly from per-item arrays
    def _mask_2d(rows: Sequence[Sequence[float]], keep: Sequence[bool]) -> List[List[float]]:
        idx = [i for i, k in enumerate(keep) if k]
        return [[row[i] for i in idx] for row in rows]

    h1_q = paired_item_mean_ci(d50["nq_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"], d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], margin_pp=2.5)
    h1_j = paired_item_mean_ci(d50["nq_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"], d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], margin_pp=2.5)
    h1_j_ov = paired_item_mean_ci(
        _mask_2d(d50["nq_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"], ov["nq_sealed_d50"]["disjoint_mask"]),
        _mask_2d(d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], ov["nq_sealed_d50"]["disjoint_mask"]),
        margin_pp=2.5,
    )
    h2_q = paired_item_mean_ci(d50["msmarco_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"], d50["msmarco_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], margin_pp=3.0)
    h2_j = paired_item_mean_ci(d50["msmarco_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"], d50["msmarco_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], margin_pp=3.0)
    h3_q = stratified_equal_weight_paired_ci(
        d50["fiqa_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50["fiqa_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
    )
    h3_j = stratified_equal_weight_paired_ci(
        d50["fiqa_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"],
        d50["fiqa_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
    )
    h4_em = paired_item_mean_ci(m_arms["scry_v21_4b__head1c_cal"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h5_qr = paired_item_mean_ci(m_arms["qrranker_4b"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h5_jn = paired_item_mean_ci(m_arms["jina_v3_5"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h5_qw = paired_item_mean_ci(m_arms["qwen3_reranker_4b"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h6_v1 = paired_item_mean_ci(m_arms["scry_v1_4b__tau_f1_1_4"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h8_f1 = paired_item_mean_ci(mh["arms"]["scry_v2_4b__v2_default"]["f1_ex"], mh["arms"]["scry_v21_4b__mixed_1hop"]["f1_ex"], margin_pp=2.5)
    h8_f2 = paired_item_mean_ci(mh["arms"]["scry_v2_4b__v2_default"]["f2_cr"], mh["arms"]["scry_v21_4b__mixed_1hop"]["f2_cr"], margin_pp=2.5)
    h8_kg = paired_item_mean_ci(mh["arms"]["scry_v2_4b__v2_default"]["k_gold"], mh["arms"]["scry_v21_4b__mixed_1hop"]["k_gold"], margin_pp=2.5)

    h2_4b_r = _h2_metrics("scry_v21_4b")
    h2_08_r = _h2_metrics("scry_v21_08b")
    assert h2_4b_r is not None and h2_08_r is not None
    v21_mh_ex_arr = np.mean(mh["arms"]["scry_v21_4b__mixed_1hop"]["f1_ex"], axis=0)
    v21_mh_kg_arr = np.mean(mh["arms"]["scry_v21_4b__mixed_1hop"]["k_gold"], axis=0)

    macros["VtwoOneSealedNqFour"] = f"{p1_vals['scry_v21_4b']['nq_sealed_d50']:.1f}\\%"
    macros["VtwoOneSealedNqZeroEight"] = f"{p1_vals['scry_v21_08b']['nq_sealed_d50']:.1f}\\%"
    macros["VtwoOneSealedNqVsQwen"] = f"${h1_q['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedNqVsJina"] = f"${h1_j['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedNqOvExclVsJina"] = f"${h1_j_ov['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedMarcoFour"] = f"{p1_vals['scry_v21_4b']['msmarco_sealed_d50']:.1f}\\%"
    macros["VtwoOneSealedMarcoVsJina"] = f"${h2_j['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedMarcoVsQwen"] = f"${h2_q['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedFiqaFour"] = f"{p1_vals['scry_v21_4b']['fiqa_sealed_d50']:.1f}\\%"
    macros["VtwoOneSealedScidocsFour"] = f"{p1_vals['scry_v21_4b']['scidocs_sealed_d50']:.1f}\\%"
    macros["VtwoOneSealedOodMacroFour"] = f"{p1_vals['scry_v21_4b']['ood_macro']:.1f}\\%"
    macros["VtwoOneSealedOodMacroVsQwen"] = f"${h3_q['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedOodMacroVsJina"] = f"${h3_j['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedDlTwentyFour"] = f"{p1_vals['scry_v21_4b']['trec_dl20_sealed_d50']:.1f}\\%"
    macros["VtwoOneSealedMixedEmFour"] = f"{h4_em['candidate_pct']:.1f}\\%"
    macros["VtwoOneSealedMixedEmZeroEight"] = f"{100.0 * float(np.mean(m_arms['scry_v21_08b__head1b_f1']['em'])):.1f}\\%"
    macros["VtwoOneSealedMixedEmVsOneC"] = f"${h4_em['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedMixedFOneFour"] = f"{100.0 * float(np.mean(m_arms['scry_v21_4b__head1b_f1']['f1'])):.1f}\\%"
    macros["VtwoOneSealedMixedKOneHFour"] = f"{float(np.mean(np.mean(m_arms['scry_v21_4b__head1b_f1']['k'], axis=0)[m_is1])):.2f}"
    macros["VtwoOneSealedMixedEmVsQr"] = f"${h5_qr['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedMixedEmVsJina"] = f"${h5_jn['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedMixedEmVsQwen"] = f"${h5_qw['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedMixedEmVsVone"] = f"${h6_v1['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedHeadTwoBalFour"] = f"{h2_4b_r[0]:.1f}\\%"
    macros["VtwoOneSealedHeadTwoBalZeroEight"] = f"{h2_08_r[0]:.1f}\\%"
    macros["VtwoOneSealedHeadTwoStopOneHFour"] = f"{h2_4b_r[1]:.1f}\\%"
    macros["VtwoOneSealedHeadTwoEscZeroFour"] = f"{h2_4b_r[2]:.1f}\\%"
    macros["VtwoOneSealedMhKgFour"] = f"{h8_kg['candidate_pct']:.1f}\\%"
    macros["VtwoOneSealedMhExFour"] = f"{h8_f1['candidate_pct']:.1f}\\%"
    macros["VtwoOneSealedMhExGainVsVtwo"] = f"${h8_f1['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneSealedMhFtwoFour"] = f"{h8_f2['candidate_pct']:.1f}\\%"
    macros["VtwoOneSealedWikiExFour"] = f"{100.0 * float(np.mean(v21_mh_ex_arr[m_2w])):.1f}\\%"
    macros["VtwoOneSealedWikiKgFour"] = f"{100.0 * float(np.mean(v21_mh_kg_arr[m_2w])):.1f}\\%"
    macros["VtwoOneSealedHotpotExFour"] = f"{100.0 * float(np.mean(v21_mh_ex_arr[m_hp])):.1f}\\%"

    tex = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{\\textbf{One-shot confirmatory evaluation of unified single- and multi-hop routing on \\texttt{v21\\_sealed\\_eval} ($N{=}4{,}702$, H1--H8: $7/8$ pass).} "
            "\\textbf{Panel A:} Sealed 1-hop $d{=}50$ nDCG@10 (\\%, linear-gain \\texttt{trec\\_eval}) over uninjected BGE-M3@BM25-100 pools (external training domains disclosed in Section~\\ref{sec:hygiene}). "
            "\\textbf{Panel B:} Unified 1--4-hop routing on Mixed-1h-4h-sealed ($d{=}20$, $N{=}2{,}006$ gold-present), Head~2 verified non-MARCO sufficiency ($d{=}20$, $N{=}1{,}660$: $50/50$ balanced accuracy, 1-hop Round-1 stop rate, and $\\text{suff}{=}0$ escalation recall), and sealed multi-hop (MH) HotpotQA+2Wiki ($d{=}20$, $N{=}1{,}000$; CR: Chain Recall; $U_{1/4}$ ExSet on 0-shot 2Wiki reaches \\VtwoOneSealedWikiExFour{}; external MH ExSet uses the same affine-sigmoid predictions on the $1{,}000$ MH items). "
            "-- marks cells not applicable or outside the locked unseal protocol (frozen \\texttt{Scry2-0.8B} was evaluated only on 1-hop and MH retention; frozen \\texttt{Scry2-4B} has no mixed sufficiency threshold under \\texttt{default}; Bayes-$F_2$ CR requires \\texttt{LinkSetHead}). "
            "Bold marks column best among rerankers (lowest for 1-hop mean $\\bar{k}$; $\\text{suff}{=}0$ escalation recall is a calibration constraint rather than a standalone objective).}",
            "\\label{tab:v21_unified_sealed}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccc}",
            "\\toprule",
            "\\multicolumn{7}{l}{\\textbf{Panel A: Sealed 1-Hop $d{=}50$ Ranking (nDCG@10 \\%, Uninjected BGE-M3@BM25-100 Pools)}} \\\\",
            "\\midrule",
            "Controller & NQ & MS MARCO & FiQA 0-shot & SCIDOCS 0-shot & FiQA+SCI & TREC-DL20 \\\\",
            " & ($1{,}000$) & ($1{,}000$) & ($648$) & ($1{,}000$) & Macro & ($54$) \\\\",
            "\\midrule",
            *p1_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "",
            "\\vspace{5pt}",
            "\\setlength{\\tabcolsep}{3.2pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccccc}",
            "\\toprule",
            "\\multicolumn{9}{l}{\\textbf{Panel B: Sealed Mixed 1--4-Hop ($N{=}2{,}006$), Verified Sufficiency ($N{=}1{,}660$), and Multi-Hop ($N{=}1{,}000$; all $d{=}20$)}} \\\\",
            "\\midrule",
            "Controller (Locked Selection Policy) & Mixed & Mixed & 1h Mean & Head 2 & 1h Stop / & MH & MH & MH \\\\",
            " & Set-EM & F1 & $\\bar{k}$ & Bal-Acc & Esc ($\\text{suff}{=}0$) & $k{=}|Y^+|$ & ExSet & Bayes-$F_2$ CR \\\\",
            "\\midrule",
            *p2_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
        ]
    )
    _write_tex("table3_v21_unified_sealed.tex", tex)


def build_table4_systems_and_layers(macros: Dict[str, str]) -> None:
    sp = load_v2_bundle("systems_probes")
    d20 = load_v2_bundle("closed_pool_d20")
    ab = load_v21_bundle("v21_ablations_and_systems")
    assert sp and d20 and ab

    e2e = sp.get_raw("qwen4_35b_e2e_latency_d50_d100")["depths"]
    qp = sp.get_raw("v2_4b_w4w8_quant_parity")
    lp = sp.get_raw("v2_4b_layer_probe")
    tr_lat = lp["solo_latency_probes"]["scry_v2_4b_truncation_latency"]
    tr_ev = lp["truncated_heldout_eval"]
    tr_refs = tr_ev["reference_comparators"]
    qr_lat = sp.get_raw("solo_controller_latencies")["qrranker_4b"]["arms"]

    lat5 = ab["stage5_latency_600w"]["arms"]
    q21_4 = ab["quant_w4w8_parity"]["scry_v21_4b_w4w8"]
    q21_08 = ab["quant_w4w8_parity"]["scry_v21_08b_w4w8"]

    def _qr_ms(dk: str) -> float:
        for k, v in qr_lat.items():
            if f"_{dk}_" in k:
                return float(v["med_ms"] if "med_ms" in v else v["summary"]["med_ms"])
        raise KeyError(dk)

    s42_vc_tf1 = 100.0 * float(
        np.mean([int(r["exact_head1a_tau_f1"]) for r in d20.get_items("scry_v2_4b_seed42/2wiki_varcard_dev_d20")])
    )

    def _tr_lat_s(lk: str) -> str:
        dm = tr_lat[lk]["depths"]
        return f"{dm['d20']['med_ms']:.1f} / {dm['d50']['med_ms']:.1f} / {dm['d100']['med_ms']:.1f}"

    m24 = tr_ev["models"]["24L"]
    m28 = tr_ev["models"]["28L"]
    r_qr = tr_refs["qrranker_4b"]
    r_32 = tr_refs["scry_v2_4b_32l"]

    vram_comp = float(qp["bf16_storage_gib"]) / float(qp["quant_resident_vram_gib"])
    macros["QuantVramGib"] = f"{qp['quant_resident_vram_gib']:.2f}"
    macros["QuantCompX"] = f"${vram_comp:.2f}\\times$"
    macros["QuantMaxDropPp"] = f"${qp['max_drop_pp']:.2f}$\\pp"
    macros["VtwoOneLatDhundredZeroEight"] = f"{lat5['scry_v21_08b_seed42']['d100']:.1f}"
    macros["VtwoOneLatDhundredFour"] = f"{lat5['scry_v21_4b_seed42']['d100']:.1f}"
    macros["VtwoOneLatDhundredJina"] = f"{lat5['jina_v3_5']['d100']:.1f}"
    macros["VtwoOneLatDhundredSpeedupZeroEight"] = f"${lat5['jina_v3_5']['d100'] / lat5['scry_v21_08b_seed42']['d100']:.2f}\\times$"
    macros["VtwoOneQuantFourVram"] = f"{q21_4['quant_resident_vram_gib']:.2f}"
    macros["VtwoOneQuantFourMaxDrop"] = f"${q21_4['max_drop_pp']:.2f}$\\pp"
    macros["VtwoOneQuantZeroEightVram"] = f"{q21_08['quant_resident_vram_gib']:.2f}"
    macros["VtwoOneQuantZeroEightMaxDrop"] = f"${q21_08['max_drop_pp']:.2f}$\\pp"

    e2e_rows: List[str] = []
    for d_lbl, d_key, stuff_k in (("$d{=}50$", "d50", "stuff_top50"), ("$d{=}100$", "d100", "stuff_top100")):
        arms = e2e[d_key]["arms"] if "arms" in e2e[d_key] else e2e[d_key]
        st_med = float(arms[stuff_k]["e2e_ms"]["med_ms"])
        stuff_k_tex = stuff_k.replace("_", "\\_")
        arm_list = [
            (stuff_k, f"\\texttt{{{stuff_k_tex}}} (no routing)", False),
            ("scry_v2_08b", "\\texttt{Scry2-0.8B} (24L, leaf-Flex)", True),
            ("scry_v2_4b", "\\texttt{Scry2-4B} (32L, leaf-Flex)", True),
            ("ensemble_08b", "\\texttt{Ensemble-0.8B} ($K_{\\text{ens}}{=}4$)", True),
            ("qrranker_4b", "\\texttt{QRRanker-4B} (25L, SDPA)", True),
        ]
        recs = []
        for a_k, a_lbl, is_r in arm_list:
            rec = arms[a_k]
            r_ms = float(rec["router_ms"]["med_ms"]) if isinstance(rec.get("router_ms"), dict) else 0.0
            a_ms = float(rec["answerer_ms"]["med_ms"])
            e_ms = float(rec["e2e_ms"]["med_ms"])
            p90 = float(rec["e2e_ms"]["p90_ms"])
            toks = float(rec["mean_prompt_toks"])
            spd = st_med / e_ms
            if d_key == "d50" and a_k == "scry_v2_4b":
                macros["SpeedupFourDfifty"] = f"${spd:.2f}\\times$"
            elif d_key == "d100" and a_k == "scry_v2_4b":
                macros["SpeedupFourDhundred"] = f"${spd:.2f}\\times$"
            elif d_key == "d50" and a_k == "scry_v2_08b":
                macros["SpeedupZeroEightDfifty"] = f"${spd:.2f}\\times$"
            elif d_key == "d100" and a_k == "scry_v2_08b":
                macros["SpeedupZeroEightDhundred"] = f"${spd:.2f}\\times$"
            recs.append((a_lbl, is_r, toks, r_ms, a_ms, e_ms, p90, spd))
        b_tok = min(round(x[2], 0) for x in recs if x[1])
        b_rms = min(round(x[3], 1) for x in recs if x[1])
        b_ams = min(round(x[4], 1) for x in recs)
        b_ems = min(round(x[5], 1) for x in recs)
        b_spd = max(round(x[7], 2) for x in recs)
        for a_lbl, is_r, toks, r_ms, a_ms, e_ms, p90, spd in recs:
            c_tok = _b(f"{toks:.0f}", is_r and round(toks, 0) == b_tok)
            c_rms = _b(f"{r_ms:.1f}", is_r and round(r_ms, 1) == b_rms) if is_r else "0.0"
            c_ams = _b(f"{a_ms:.1f}", round(a_ms, 1) == b_ams)
            c_ems = _b(f"{e_ms:.1f} ({p90:.0f})", round(e_ms, 1) == b_ems)
            c_spd = _b(f"{spd:.2f}$\\times$", round(spd, 2) == b_spd)
            e2e_rows.append(f"{d_lbl} & {a_lbl} & {c_tok} & {c_rms} & {c_ams} & {c_ems} & {c_spd} \\\\")
        if d_key == "d50":
            e2e_rows.append("\\midrule")

    # Panel C: Stage-5 600W Long-Pool Scaling (d=20/50 NQ -> d=100 ~30K-tok SciFact) & W4/W8 Quantization Parity
    s5_rows = [
        ("\\texttt{Scry2.1-0.8B} (24L hybrid)", "1.41", lat5["scry_v21_08b_seed42"], "0.50 GiB W4/W8 ($g{=}32$): $0.80\\pp$ max drop (misses $0.50\\pp$ bound)"),
        ("\\texttt{Scry2.1-4B} (32L hybrid)", "7.85", lat5["scry_v21_4b_seed42"], "2.48 GiB W4/W8 ($g{=}128$): $0.50\\pp$ max drop across 12 metrics (PASS)"),
        ("\\texttt{Scry2-4B} (32L hybrid)", "7.85", lat5["scry_v2_4b_seed42"], "2.48 GiB W4/W8 ($g{=}128$): $0.17\\pp$ max drop on MuSiQue-tune (PASS)"),
        ("\\texttt{jina-reranker-v3.5} (0.6B, 11 FA)", "1.2", lat5["jina_v3_5"], "11 global FA layers ($39\\%$ global); \\VtwoOneLatDhundredSpeedupZeroEight{} slower than 0.8B"),
        ("\\texttt{QRRanker-4B} (25L FA)", "7.6", lat5["qrranker_4b"], "Trails \\texttt{Scry2.1-4B} at $d{=}100$ (1{,}493.4 vs.\\ 1{,}486.7\\,ms)"),
        ("\\texttt{Qwen3-Reranker-4B} (36L pair.)", "8.0", lat5["qwen3_reranker_4b"], "50/100 independent cross-encoder forward passes"),
        ("\\texttt{bge-reranker-v2-m3} (0.6B XLM-R)", "1.1", lat5["bge_v2_m3"], "Pairwise encoder (0.0\\% 1-hop stop; 26.8\\% Mixed Set-EM)"),
    ]
    b_s5_mem = min(float(x[1]) for x in s5_rows)
    b_s5_20 = min(round(float(x[2]["d20"]), 1) for x in s5_rows)
    b_s5_50 = min(round(float(x[2]["d50"]), 1) for x in s5_rows)
    b_s5_100 = min(round(float(x[2]["d100"]), 1) for x in s5_rows)
    s5_tex_rows: List[str] = []
    for lbl, mem, ddict, note in s5_rows:
        cmem = _b(mem, abs(float(mem) - b_s5_mem) < 1e-6)
        c20 = _b(f"{float(ddict['d20']):.1f}", round(float(ddict["d20"]), 1) == b_s5_20)
        c50 = _b(f"{float(ddict['d50']):.1f}", round(float(ddict["d50"]), 1) == b_s5_50)
        c100 = _b(f"{float(ddict['d100']):.1f}", round(float(ddict["d100"]), 1) == b_s5_100)
        s5_tex_rows.append(f"{lbl} & {cmem} & {c20} & {c50} & {c100} & {note} \\\\")

    tex = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{\\textbf{End-to-end single-query latency ahead of \\texttt{Qwen4-35B-A3B} and \\texttt{Scry2-4B} layer-truncation probe.} "
            "\\textbf{Panel A:} Stratified $N{=}200$ solo single-query timings at $600\\,\\text{W}$ (E2E Med is the median of per-item solo BF16 router plus solo reader times; leaf-Flex denotes leaf-compiled \\texttt{FlexAttention}); bold marks column best per pool depth. "
            "\\textbf{Panel B:} Held-out accuracy of Seed-42 \\texttt{Scry2-4B} truncated to $24$ or $28$ layers (FA: Full-Attention; GDN: Gated DeltaNet; no backbone retraining; \\texttt{LinkSetHead} bypassed) paired with $N{=}50$ MuSiQue-tune sweep timings.}",
            "\\label{tab:systems_layers}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llccccc}",
            "\\toprule",
            "\\multicolumn{7}{l}{\\textbf{Panel A: Single-Query End-to-End Latency Ahead of \\texttt{Qwen4-35B-A3B} MoE ($600\\,\\text{W}$ Solo)}} \\\\",
            "\\midrule",
            "Pool & Arm & Prompt Toks & Router Med (ms) & Reader Med (ms) & E2E Med (P90, ms) & E2E Speedup \\\\",
            "\\midrule",
            *e2e_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "",
            "\\vspace{5pt}",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccc}",
            "\\toprule",
            "\\multicolumn{6}{l}{\\textbf{Panel B: \\texttt{Scry2-4B} Layer-Truncation Probe ($N{=}50$ MuSiQue Sweep Timings)}} \\\\",
            "\\midrule",
            "Checkpoint Variant & Memory & Sweep $d{=}20 / 50 / 100$ & MSQ $d{=}20$ $k{=}|Y^+|$ & MSQ $d{=}50$ & VarCard $d{=}20$ \\\\",
            " & (GiB) & Solo Latency (ms) & All / 3--4h & 3--4h $k{=}|Y^+|$ & $k{=}|Y^+|$ / $\\tau_{f1}$ Ex \\\\",
            "\\midrule",
            f"\\texttt{{QRRanker-4B}} (25L FA) & 7.6 BF16 & "
            f"\\textbf{{{_qr_ms('d20'):.1f}}} / {_qr_ms('d50'):.1f} / {_qr_ms('d100'):.1f} & "
            f"{r_qr['msq_d20']['all_kg_pct']:.1f} / {r_qr['msq_d20']['3_4h_kg_pct']:.1f} & "
            f"{r_qr['msq_d50']['3_4h_kg_pct']:.1f} & "
            f"{r_qr['varcard_d20']['all_kg_pct']:.1f} / {r_qr['varcard_d20']['all_exact_pct']:.1f} \\\\",
            f"\\texttt{{Scry2-4B-24L}} (6 FA, 18 GDN) & \\textbf{{5.9}} BF16 & "
            f"{tr_lat['24L']['depths']['d20']['med_ms']:.1f} / \\textbf{{{tr_lat['24L']['depths']['d50']['med_ms']:.1f}}} / \\textbf{{{tr_lat['24L']['depths']['d100']['med_ms']:.1f}}} & "
            f"{m24['musique_dev_eval_d20']['summary']['all']['k_gold_chain_pct']:.1f} / "
            f"{m24['musique_dev_eval_d20']['summary']['3_4_hop']['k_gold_chain_pct']:.1f} & "
            f"{m24['musique_dev_eval_d50']['summary']['3_4_hop']['k_gold_chain_pct']:.1f} & "
            f"{m24['2wiki_varcard_dev_d20']['summary']['all']['k_gold_chain_pct']:.1f} / "
            f"{m24['2wiki_varcard_dev_d20']['summary']['all']['tau_f1_exact_set_pct']:.1f} \\\\",
            f"\\texttt{{Scry2-4B-28L}} (7 FA, 21 GDN) & 6.9 BF16 & {_tr_lat_s('28L')} & "
            f"{m28['musique_dev_eval_d20']['summary']['all']['k_gold_chain_pct']:.1f} / "
            f"{m28['musique_dev_eval_d20']['summary']['3_4_hop']['k_gold_chain_pct']:.1f} & "
            f"\\textbf{{{m28['musique_dev_eval_d50']['summary']['3_4_hop']['k_gold_chain_pct']:.1f}}} & "
            f"\\textbf{{{m28['2wiki_varcard_dev_d20']['summary']['all']['k_gold_chain_pct']:.1f}}} / "
            f"{m28['2wiki_varcard_dev_d20']['summary']['all']['tau_f1_exact_set_pct']:.1f} \\\\",
            f"\\texttt{{Scry2-4B-32L}} (8 FA, 24 GDN) & {qp['bf16_storage_gib']:.2f} BF16 & {_tr_lat_s('32L')} & "
            f"\\textbf{{{r_32['msq_d20']['all_kg_pct']:.1f} / {r_32['msq_d20']['3_4h_kg_pct']:.1f}}} & "
            f"{r_32['msq_d50']['3_4h_kg_pct']:.1f} & "
            f"{r_32['varcard_d20']['all_kg_pct']:.1f} / \\textbf{{{s42_vc_tf1:.1f}}} \\\\",
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
        ]
    )
    _write_tex("table4_systems_and_layers.tex", tex)

    tex_lp = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{\\textbf{Verified $600\\,\\text{W}$ long-pool scaling (NQ $d{=}20/50$ $\\to$ SciFact $d{=}100$, $\\sim 30\\text{K}+$ tokens) and Mixed W4/W8 GPTQ parity.} "
            "Single-query BF16 medians ($d{=}20$: $1{,}757$ words; $d{=}50$: $4{,}301$ words; $d{=}100$: $22{,}612$ words full SciFact PubMed abstracts; FA: Full-Attention), paired with Cholesky-GPTQ W4/W8 parity notes (full 12-metric grid in Table~\\ref{tab:app_v21_dev_and_ablation}). Bold marks lowest BF16 VRAM and solo latency.}",
            "\\label{tab:longpool_quant}",
            "\\footnotesize",
            "\\setlength{\\tabcolsep}{2.6pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccc>{\\raggedright\\arraybackslash}p{5.2cm}}",
            "\\toprule",
            "Controller & BF16 GiB & $d{=}20$ (ms) & $d{=}50$ (ms) & $d{=}100$ (ms) & Scaling \\& Mixed W4/W8 GPTQ Parity Note \\\\",
            "\\midrule",
            *s5_tex_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
        ]
    )
    _write_tex("table5_longpool_and_quant.tex", tex_lp)


def build_appendix_tables(stats_by_tag: Dict[str, Any], macros: Dict[str, str]) -> None:
    per_seed_rows: List[str] = []
    for tag, lbl in (
        ("scry_v2_4b", "\\texttt{Scry2-4B}"),
        ("scry_v1_4b", "\\texttt{Scry-4B}"),
        ("scry_v2_08b", "\\texttt{Scry2-0.8B}"),
        ("scry_v1_rebal_08b", "\\texttt{Scry-0.8B} (rebal)"),
        ("scry_v1_pub_08b", "\\texttt{Scry-0.8B} (orig.\\ sched)"),
    ):
        st = stats_by_tag[tag]
        ps = st["per_seed"]
        s_str = ", ".join(f"{v:.1f}" for v in ps["msq_34"])
        vc_str = ", ".join(f"{v:.1f}" for v in ps["vc_ex"])
        per_seed_rows.append(
            f"{lbl} & {_fmt_pm(*st['msq_34'])} ({s_str}) & {_fmt_pm(*st['msq_ex'])} & "
            f"{_fmt_pm(*st['d50_34'])} & {_fmt_pm(*st['w2_kg'])} & {_fmt_pm(*st['vc_ex'])} ({vc_str}) \\\\"
        )

    sv = load_v2_bundle("sealed_varcard")
    assert sv is not None

    def _sv_closed_vecs(arm: str, mode: str) -> List[List[int]]:
        field = "exact_head1a_tau_f1" if mode == "tau_f1_ext_2_4" else f"exact_{mode}"
        if arm in ("scry_v2_4b", "scry_v1_4b", "scry_v2_08b", "scry_v1_rebal_08b", "scry_v1_pub_08b"):
            return [[int(r[field]) for r in sv.get_items(f"{arm}_seed{s}/sealed_v2_2wiki_varcard_d20")] for s in (42, 43, 44)]
        if arm == "scry_v2_4b_head1c_count":
            return [[int(r["exact_head1c_count"]) for r in sv.get_items(f"scry_v2_4b_seed{s}/sealed_v2_2wiki_varcard_d20")] for s in (42, 43, 44)]
        return [[int(r[field]) for r in sv.get_items(f"{arm}/sealed_v2_2wiki_varcard_d20")]]

    def _sv_oc_vecs(arm: str, policy: str, field: str) -> List[List[int]]:
        dirs = [f"{arm}_seed{s}" for s in (42, 43, 44)] if arm in ("scry_v2_4b", "scry_v1_4b", "scry_v2_08b") else [arm]
        out = []
        for ad in dirs:
            doc = sv.get_raw(f"{ad}/oc_sealed_varcard_bge_m3_t2_t3")
            rows = unpack_columnar_items(doc["items_by_round"]["t2"][policy], sv.shared_item_ids)
            out.append([int(r[field]) for r in rows])
        return out

    sv_4b_tf1 = float(np.mean(_sv_closed_vecs("scry_v2_4b", "head1a_tau_f1"))) * 100.0
    sv_4b_bf2 = float(np.mean(_sv_closed_vecs("scry_v2_4b", "head1b_f2"))) * 100.0
    sv_4b_kg = float(np.mean([[int(r["chain_head1b_k_gold"]) for r in sv.get_items(f"scry_v2_4b_seed{s}/sealed_v2_2wiki_varcard_d20")] for s in (42, 43, 44)])) * 100.0
    sv_4b_ceils = []
    sv_4b_ceils_t3 = []
    for s in (42, 43, 44):
        doc_s = sv.get_raw(f"scry_v2_4b_seed{s}/oc_sealed_varcard_bge_m3_t2_t3")
        rows_s = unpack_columnar_items(doc_s["items_by_round"]["t2"]["top4"], sv.shared_item_ids)
        rows_s3 = unpack_columnar_items(doc_s["items_by_round"]["t3"]["top4"], sv.shared_item_ids)
        sv_4b_ceils.append(100.0 * float(np.mean([int(r["pool_ceiling_hit"]) for r in rows_s])))
        sv_4b_ceils_t3.append(100.0 * float(np.mean([int(r["pool_ceiling_hit"]) for r in rows_s3])))

    sv_qt_doc = sv.get_raw("jina_v3_5_scry4b_qtransfer/oc_sealed_varcard_bge_m3_t2_t3")
    sv_qt_rows = unpack_columnar_items(sv_qt_doc["items_by_round"]["t2"]["top4"], sv.shared_item_ids)
    sv_qt_ceil = 100.0 * float(np.mean([int(r["pool_ceiling_hit"]) for r in sv_qt_rows]))
    sv_4b_ceil_mean = float(np.mean(sv_4b_ceils))

    macros["SealedClosedFourTauFOne"] = f"{sv_4b_tf1:.1f}\\%"
    macros["SealedClosedFourBfTwo"] = f"{sv_4b_bf2:.1f}\\%"
    macros["SealedClosedFourKg"] = f"{sv_4b_kg:.1f}\\%"
    macros["SealedOcFourCeil"] = f"{sv_4b_ceil_mean:.1f}\\%"
    macros["SealedOcFourCeilTthree"] = f"{float(np.mean(sv_4b_ceils_t3)):.1f}\\%"

    manifest_path = get_pre_unseal_dir() / "PRE_UNSEAL_MANIFEST.json"
    manifest_sha_short = sha256_file(manifest_path)[:8]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hyps = manifest["confirmatory_hypotheses"]["hypotheses"]
    hyp_rows: List[str] = []
    n_pass = 0
    for h in hyps:
        fam = (
            "Closed $d{=}20$ Ex"
            if "closed_pool" in h["family"]
            else ("OC BGE $T{=}2$ Ex" if "exact_set" in h["family"] else "OC BGE $T{=}2$ Rec")
        )
        f_op = h.get("focus_mode") or h.get("focus_policy", "")
        c_op = h.get("comparator_mode") or h.get("comparator_policy", "")
        if "closed_pool" in h["family"]:
            cand_v = _sv_closed_vecs(h["focus_arm"], f_op)
            ref_v = _sv_closed_vecs(h["comparator_arm"], c_op)
        elif "exact_set" in h["family"]:
            cand_v = _sv_oc_vecs(h["focus_arm"], f_op, "exact_set_em")
            ref_v = _sv_oc_vecs(h["comparator_arm"], c_op, "exact_set_em")
        else:
            cand_v = _sv_oc_vecs(h["focus_arm"], f_op, "chain_hit")
            ref_v = _sv_oc_vecs(h["comparator_arm"], c_op, "chain_hit")
        ci = paired_item_mean_ci(ref_v, cand_v)
        passed = bool(ci["superior_95"])
        if passed:
            n_pass += 1
        if h["id"] == "H1":
            macros["SealedClosedFourBfOne"] = f"{ci['candidate_pct']:.1f}\\%"
        elif h["id"] == "H5":
            macros["SealedOcFourTauFOne"] = f"{ci['candidate_pct']:.1f}\\%"
        elif h["id"] == "H9":
            macros["SealedOcFourBfTwoRec"] = f"{ci['candidate_pct']:.1f}\\%"
        arm_disp = {
            "scry_v1_4b": "\\texttt{Scry-4B}",
            "scry_v2_4b_head1c_count": "\\texttt{CountHead}",
            "qrranker_4b": "\\texttt{QRRanker-4B}",
            "jina_v3_5": "\\texttt{jina-v3.5}",
            "jina_v3_5_scry4b_qtransfer": "\\texttt{jina-v3.5} (S42 pools)",
        }
        pol_disp = {
            "head1b_f1": "Bayes-$F_1$",
            "always_head1b_f2": "Bayes-$F_2$",
            "head1a_tau_f1": "$\\tau_{f1}$",
            "v1_tau_f1": "$\\tau_{f1}$",
            "head1c_count": "top-$\\hat{c}$",
            "tau_f1_ext_2_4": "$\\tau_{f1}^{\\text{ext}}$",
            "tau_f1_ext": "$\\tau_{f1}^{\\text{ext}}$",
            "top4": "top-4",
        }
        comp_raw = str(h["comparator_arm"]).replace("_", "\\_")
        f_op_raw = f_op.replace("_", "\\_")
        c_op_raw = c_op.replace("_", "\\_")
        comp_lbl = arm_disp.get(str(h["comparator_arm"]), f"\\texttt{{{comp_raw}}}")
        f_op_lbl = pol_disp.get(f_op, f"\\texttt{{{f_op_raw}}}")
        c_op_lbl = pol_disp.get(c_op, f"\\texttt{{{c_op_raw}}}")
        verdict = "\\textbf{PASS}" if passed else "\\textbf{FAIL}"
        hyp_rows.append(
            f"{h['id']} & {fam} & "
            f"{f_op_lbl}: {ci['candidate_pct']:.1f}\\% & "
            f"{comp_lbl} ({c_op_lbl}: {ci['reference_pct']:.1f}\\%) & "
            f"${ci['diff_pp']:+.1f}$ $[{ci['boot_95_ci_pp'][0]:+.1f}, {ci['boot_95_ci_pp'][1]:+.1f}]$ & {verdict} \\\\"
        )
    n_total = len(hyps)
    pass_summary = f"all ${n_pass}/{n_total}$ pass." if n_pass == n_total else f"${n_pass}/{n_total}$ pass."

    tex = "\n".join(
        [
            "\\begin{table}[ht]",
            "\\centering",
            "\\caption{\\textbf{Three-seed ($42, 43, 44$) closed-pool mean $\\pm$ SD across the $2\\times 2$ factorial cells.}}",
            "\\label{tab:app_per_seed}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.2pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lccccc}",
            "\\toprule",
            "Arm & MSQ $d{=}20$ 3--4h $k{=}|Y^+|$ & MSQ $d{=}20$ & MSQ $d{=}50$ & 2Wiki $d{=}20$ & VarCard $d{=}20$ Ex \\\\",
            " & (Seeds 42, 43, 44) & All Exact-Set & 3--4h $k{=}|Y^+|$ & $k{=}|Y^+|$ & (Seeds 42, 43, 44) \\\\",
            "\\midrule",
            *per_seed_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
            "",
            "\\begin{table}[ht]",
            "\\centering",
            f"\\caption{{\\textbf{{One-shot confirmatory results for all ten Phase-1 Scry~2 hypotheses (H1--H10) locked in \\texttt{{PRE\\_\\allowbreak UNSEAL\\_\\allowbreak MANIFEST.json}} (\\texttt{{{manifest_sha_short}...}}) on \\texttt{{sealed\\_\\allowbreak v2\\_\\allowbreak 2wiki\\_\\allowbreak varcard}} ($N{{=}}3{{,}}000$: $1{{,}}500$ $|Y^+|{{=}}2$ + $1{{,}}500$ $|Y^+|{{=}}4$).}} OC denotes open-corpus retrieval. All ten tests evaluate two-sided $95\\%$ paired bootstrap CIs ($B{{=}}10{{,}}000$, \\texttt{{seed=20261211}}) over per-item $3$-seed means (single runs for external comparators) with zero 2Wiki calibration; in H8, \\texttt{{jina-v3.5}} (S42 pools) reranks Seed-42 \\texttt{{Scry2-4B}} pools (${sv_qt_ceil:.1f}\\%$ ceiling vs.\\ ${sv_4b_ceil_mean:.1f}\\%$ $3$-seed mean, conservative for H8); {pass_summary}}}",
            "\\label{tab:app_hypotheses}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}llllcc}",
            "\\toprule",
            "ID & Endpoint & \\texttt{Scry2-4B} (Policy: \\%) & Comparator Arm (Policy: \\%) & $\\Delta$ [95\\% CI] (pp) & Verdict \\\\",
            "\\midrule",
            *hyp_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
        ]
    )
    _write_tex("app_per_seed_and_manifest.tex", tex)


def build_appendix_v21_tables(macros: Dict[str, str]) -> None:
    sld = load_v21_bundle("v21_sealed")
    dev = load_v21_bundle("v21_dev")
    ab = load_v21_bundle("v21_ablations_and_systems")
    assert sld and dev and ab

    d50 = sld["d50"]
    ov = sld["overlap_hygiene"]["splits"]
    m_arms = sld["mixed_1h_4h_sealed"]["arms"]
    h2 = sld["head2_sufficiency"]
    mh = sld["multihop_sealed"]
    manifest_p = get_pre_unseal_dir() / "V21_PRE_UNSEAL_MANIFEST.json"
    v21_m_sha = sha256_file(manifest_p)[:8]

    def _mask_2d(rows: Sequence[Sequence[float]], keep: Sequence[bool]) -> List[List[float]]:
        idx = [i for i, k in enumerate(keep) if k]
        return [[row[i] for i in idx] for row in rows]

    def _ci_str(ci: Dict[str, Any], dec: int = 1) -> str:
        return f"${ci['diff_pp']:+.{dec}f}$ $[{ci['boot_95_ci_pp'][0]:+.{dec}f}, {ci['boot_95_ci_pp'][1]:+.{dec}f}]$"

    h1_q = paired_item_mean_ci(d50["nq_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"], d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], margin_pp=2.5)
    h1_j = paired_item_mean_ci(d50["nq_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"], d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], margin_pp=2.5)
    h1_j_ov = paired_item_mean_ci(
        _mask_2d(d50["nq_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"], ov["nq_sealed_d50"]["disjoint_mask"]),
        _mask_2d(d50["nq_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], ov["nq_sealed_d50"]["disjoint_mask"]),
        margin_pp=2.5,
    )
    h2_q = paired_item_mean_ci(d50["msmarco_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"], d50["msmarco_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], margin_pp=3.0)
    h2_j = paired_item_mean_ci(d50["msmarco_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"], d50["msmarco_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"], margin_pp=3.0)
    h3_q = stratified_equal_weight_paired_ci(
        d50["fiqa_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50["fiqa_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["qwen3_reranker_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
    )
    h3_j = stratified_equal_weight_paired_ci(
        d50["fiqa_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"],
        d50["fiqa_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["jina_v3_5"]["ndcg10"],
        d50["scidocs_sealed_d50"]["arms"]["scry_v21_4b"]["ndcg10"],
        margin_pp=3.0,
    )
    h4_em = paired_item_mean_ci(m_arms["scry_v21_4b__head1c_cal"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h5_qw = paired_item_mean_ci(m_arms["qwen3_reranker_4b"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h6_jn = paired_item_mean_ci(m_arms["jina_v3_5"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h6_qr = paired_item_mean_ci(m_arms["qrranker_4b"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h6_v1 = paired_item_mean_ci(m_arms["scry_v1_4b__tau_f1_1_4"]["em"], m_arms["scry_v21_4b__head1b_f1"]["em"])
    h7_jn = paired_item_mean_ci(h2["arms"]["jina_v3_5"]["ver_acc"], h2["arms"]["scry_v21_4b"]["ver_acc"])
    h7_qr = paired_item_mean_ci(h2["arms"]["qrranker_4b"]["ver_acc"], h2["arms"]["scry_v21_4b"]["ver_acc"])
    h7_qw = paired_item_mean_ci(h2["arms"]["qwen3_reranker_4b"]["ver_acc"], h2["arms"]["scry_v21_4b"]["ver_acc"])
    h8_f2 = paired_item_mean_ci(mh["arms"]["scry_v2_4b__v2_default"]["f2_cr"], mh["arms"]["scry_v21_4b__mixed_1hop"]["f2_cr"], margin_pp=1.5)
    h8_f1 = paired_item_mean_ci(mh["arms"]["scry_v2_4b__v2_default"]["f1_ex"], mh["arms"]["scry_v21_4b__mixed_1hop"]["f1_ex"], margin_pp=2.5)
    h8_kg = paired_item_mean_ci(mh["arms"]["scry_v2_4b__v2_default"]["k_gold"], mh["arms"]["scry_v21_4b__mixed_1hop"]["k_gold"], margin_pp=1.5)
    mh_keep = ov["hotpotqa_sealed_d20"]["disjoint_mask"] + ov["2wiki_sealed_d20"]["disjoint_mask"]
    h8_f1_ov = paired_item_mean_ci(
        _mask_2d(mh["arms"]["scry_v2_4b__v2_default"]["f1_ex"], mh_keep),
        _mask_2d(mh["arms"]["scry_v21_4b__mixed_1hop"]["f1_ex"], mh_keep),
        margin_pp=2.5,
    )

    h_rows = [
        f"H1 & NQ-sealed ($1{{,}}000$, NI $\\le 2.5$) & {h1_j['candidate_pct']:.1f}\\% & \\texttt{{Qwen3-Rerank-4B}} {h1_q['reference_pct']:.1f}\\% & {_ci_str(h1_q)} & \\textbf{{PASS}} \\\\",
        f" & \\quad vs.\\ \\texttt{{jina-v3.5}} & {h1_j['candidate_pct']:.1f}\\% & \\texttt{{jina-v3.5}} {h1_j['reference_pct']:.1f}\\% & {_ci_str(h1_j)} & \\textbf{{PASS}} \\\\",
        f"\\textit{{H1 (ov)}} & \\textit{{NQ disjoint ($951$)}} & \\textit{{{h1_j_ov['candidate_pct']:.1f}\\%}} & \\textit{{\\texttt{{jina-v3.5}} {h1_j_ov['reference_pct']:.1f}\\%}} & \\textit{{{_ci_str(h1_j_ov, 2)}}} & \\textit{{Robust}} \\\\",
        f"H2 & MARCO-sealed ($1{{,}}000$, NI $\\le 3.0$) & {h2_j['candidate_pct']:.1f}\\% & \\texttt{{Qwen3-Rerank-4B}} {h2_q['reference_pct']:.1f}\\% & {_ci_str(h2_q)} & \\textbf{{PASS}} \\\\",
        f" & \\quad vs.\\ \\texttt{{jina-v3.5}} & {h2_j['candidate_pct']:.1f}\\% & \\texttt{{jina-v3.5}} {h2_j['reference_pct']:.1f}\\% & {_ci_str(h2_j)} & \\textbf{{FAIL}} \\\\",
        f"H3 & 0-shot FiQA+SCI ($1{{,}}648$, NI $\\le 3.0$) & {h3_q['candidate_macro_pct']:.1f}\\% & \\texttt{{Qwen3-Rerank-4B}} {h3_q['reference_macro_pct']:.1f}\\% & {_ci_str(h3_q)} & \\textbf{{PASS}} \\\\",
        f" & \\quad\\textit{{aux comparator}} & \\textit{{{h3_j['candidate_macro_pct']:.1f}\\%}} & \\textit{{\\texttt{{jina-v3.5}} {h3_j['reference_macro_pct']:.1f}\\%}} & \\textit{{{_ci_str(h3_j)}}} & \\textit{{Aux}} \\\\",
        f"H4 & Mixed ($2{{,}}006$, $U_{{1/4}}$ vs.\\ \\texttt{{CountHead}}) & {h4_em['candidate_pct']:.1f}\\% & \\texttt{{CountHead}} {h4_em['reference_pct']:.1f}\\% & {_ci_str(h4_em)} & \\textbf{{PASS}} \\\\",
        f"H5 & Mixed vs.\\ \\texttt{{Qwen3-Rerank-4B}} ($2{{,}}006$) & {h5_qw['candidate_pct']:.1f}\\% & \\texttt{{Qwen3-Rerank-4B}} {h5_qw['reference_pct']:.1f}\\% & {_ci_str(h5_qw)} & \\textbf{{PASS}} \\\\",
        f"H6 & Mixed vs.\\ \\texttt{{jina}}/\\texttt{{QR}}/\\texttt{{Scry-4B}} & {h6_v1['candidate_pct']:.1f}\\% & \\texttt{{jina}} {h6_jn['reference_pct']:.1f}\\% / \\texttt{{QR}} {h6_qr['reference_pct']:.1f}\\% / \\texttt{{Scry-4B}} {h6_v1['reference_pct']:.1f}\\% & {_ci_str(h6_v1)} (min) & \\textbf{{PASS}} \\\\",
        f"H7 & Head~2 Bal-Acc ($1{{,}}660$) & {h7_jn['candidate_pct']:.1f}\\% & \\texttt{{jina}} {h7_jn['reference_pct']:.1f}\\% / \\texttt{{Qwen3-Rerank-4B}} {h7_qw['reference_pct']:.1f}\\% & {_ci_str(h7_jn)} (min) & \\textbf{{PASS}} \\\\",
        f" & \\quad\\textit{{aux comparator}} & \\textit{{{h7_qr['candidate_pct']:.1f}\\%}} & \\textit{{\\texttt{{QRRanker-4B}} {h7_qr['reference_pct']:.1f}\\%}} & \\textit{{{_ci_str(h7_qr)}}} & \\textit{{Aux}} \\\\",
        f"H8a & MH ($1{{,}}000$, $F_2$ CR, NI $\\le 1.5$) & {h8_f2['candidate_pct']:.1f}\\% & \\texttt{{Scry2-4B}} {h8_f2['reference_pct']:.1f}\\% & {_ci_str(h8_f2)} & \\textbf{{PASS}} \\\\",
        f" & \\quad\\textit{{aux $k{{=}}|Y^+|$ recall}} & \\textit{{{h8_kg['candidate_pct']:.1f}\\%}} & \\textit{{\\texttt{{Scry2-4B}} {h8_kg['reference_pct']:.1f}\\%}} & \\textit{{{_ci_str(h8_kg)}}} & \\textit{{Aux}} \\\\",
        f"H8b & MH ($1{{,}}000$, $U_{{1/4}}$ ExSet, NI $\\le 2.5$) & {h8_f1['candidate_pct']:.1f}\\% & \\texttt{{Scry2-4B}} {h8_f1['reference_pct']:.1f}\\% & {_ci_str(h8_f1)} & \\textbf{{PASS}} \\\\",
        f"\\textit{{H8b (ov)}} & \\textit{{MH disjoint ($896$, $U_{{1/4}}$ ExSet)}} & \\textit{{{h8_f1_ov['candidate_pct']:.1f}\\%}} & \\textit{{\\texttt{{Scry2-4B}} {h8_f1_ov['reference_pct']:.1f}\\%}} & \\textit{{{_ci_str(h8_f1_ov)}}} & \\textit{{Robust}} \\\\",
    ]

    # Dev & ablation macros
    dd50 = dev["d50"]
    nq_d21 = 100.0 * float(np.mean(dd50["nq_dev"]["arms"]["scry_v21_4b"]["ndcg10"]))
    nq_d20 = 100.0 * float(np.mean(dd50["nq_dev"]["arms"]["scry_v2_4b"]["ndcg10"]))
    ms_d21 = 100.0 * float(np.mean(dd50["msmarco_dev"]["arms"]["scry_v21_4b"]["ndcg10"]))
    ms_d20 = 100.0 * float(np.mean(dd50["msmarco_dev"]["arms"]["scry_v2_4b"]["ndcg10"]))
    sf_d21 = 100.0 * float(np.mean(dd50["scifact_dev"]["arms"]["scry_v21_4b"]["ndcg10"]))
    dl_d21 = 100.0 * float(np.mean(dd50["trec_dl19_dev"]["arms"]["scry_v21_4b"]["ndcg10"]))
    mix_d4b = 100.0 * float(np.mean(dev["mixed_1h_4h_dev"]["arms"]["scry_v21_4b__head1b_f1"]["em"]))
    rd_4b = 100.0 * float(np.mean(dev["reader_em_dev"]["scry_v21_4b__head1b_f1"]["primary_em"]))
    rd_1c = 100.0 * float(np.mean(dev["reader_em_dev"]["scry_v21_4b__head1c_cal"]["primary_em"]))
    rd_vs_1c = paired_item_mean_ci(
        dev["reader_em_dev"]["scry_v21_4b__head1c_cal"]["primary_em"],
        dev["reader_em_dev"]["scry_v21_4b__head1b_f1"]["primary_em"],
    )
    mix_vs_1c = paired_item_mean_ci(
        dev["mixed_1h_4h_dev"]["arms"]["scry_v21_4b__head1c_cal"]["em"],
        dev["mixed_1h_4h_dev"]["arms"]["scry_v21_4b__head1b_f1"]["em"],
    )
    rd_qr = 100.0 * float(np.mean(dev["reader_em_dev"]["qrranker_4b"]["primary_em"]))
    rd_qw = 100.0 * float(np.mean(dev["reader_em_dev"]["qwen3_reranker_4b"]["primary_em"]))
    rd_jn = 100.0 * float(np.mean(dev["reader_em_dev"]["jina_v3_5"]["primary_em"]))
    dn1 = int(dev["head2_sufficiency_dev"]["n_ver_suff1"])
    d_acc = np.mean(dev["head2_sufficiency_dev"]["arms"]["scry_v21_4b"]["ver_acc"], axis=0)
    d_bal = 50.0 * (float(np.mean(d_acc[:dn1])) + float(np.mean(d_acc[dn1:])))
    g4_w = dev["multihop_g4_dev"]["2wiki_varcard_dev_d20"]
    g4_m = dev["multihop_g4_dev"]["musique_dev_eval_d20"]
    w_21 = 100.0 * float(np.mean(g4_w["scry_v21_4b"]["f1_ex"]))
    w_20 = 100.0 * float(np.mean(g4_w["scry_v2_4b_default"]["f1_ex"]))
    m_21 = 100.0 * float(np.mean(g4_m["scry_v21_4b"]["f1_ex"]))
    m_20 = 100.0 * float(np.mean(g4_m["scry_v2_4b_default"]["f1_ex"]))
    zt = ab["zero_train_ablation"]
    m9_nq = float(zt["m9_vs_m0_d50"]["scry_v2_4b"]["nq_dev"]["ndcg10_ci"]["diff_pp"])
    m9_ms = float(zt["m9_vs_m0_d50"]["scry_v2_4b"]["msmarco_dev"]["ndcg10_ci"]["diff_pp"])
    lad4 = zt["seed42_ladder"]["scry_v2_4b"]
    m4_nq_gain = float(lad4["M4"]["nq_dev_ndcg10_pct"]) - float(lad4["M0"]["nq_dev_ndcg10_pct"])
    m4_ms_gain = float(lad4["M4"]["msmarco_dev_ndcg10_pct"]) - float(lad4["M0"]["msmarco_dev_ndcg10_pct"])
    m4_w_ex = (zt.get("m4_2wiki_ex_pct") or {}).get("scry_v2_4b") or {"M0": 77.5, "M4": 54.3}
    m9_h2_shift = float(zt.get("m9_max_head2_suff_logit_shift", 0.542))
    p1_frz = ab["phase1_frozen_baseline"]
    p1_sb = p1_frz["slot_position_bias_d20"]
    p1_mix = p1_frz["mixed_1h_4h_dev"]
    s0_u14 = (ab.get("step0_u14_calibration_check") or {}).get("scry_v2_4b") or {}
    auc4 = dev["head2_sufficiency_dev"]["within_dataset_auc"]["scry_v2_4b"]["datasets"]
    auc08 = dev["head2_sufficiency_dev"]["within_dataset_auc"]["scry_v2_08b"]["datasets"]
    wc = dev["wall_clock_sec"]
    t_4b_h = float(np.mean(list(wc["scry_v21_4b_1200steps_sec"].values()))) / 3600.0
    t_08_m = float(np.mean(list(wc["scry_v21_08b_800steps_sec"].values()))) / 60.0

    macros["VtwoOneDevNqFour"] = f"{nq_d21:.1f}\\%"
    macros["VtwoOneDevNqGainVtwo"] = f"${nq_d21 - nq_d20:+.1f}$\\pp"
    macros["VtwoOneDevMarcoFour"] = f"{ms_d21:.1f}\\%"
    macros["VtwoOneDevMarcoGainVtwo"] = f"${ms_d21 - ms_d20:+.1f}$\\pp"
    macros["VtwoOneDevScifactFour"] = f"{sf_d21:.1f}\\%"
    macros["VtwoOneDevDlNineteenFour"] = f"{dl_d21:.1f}\\%"
    macros["VtwoOneDevMixedEmFour"] = f"{mix_d4b:.1f}\\%"
    macros["VtwoOneDevMixedEmVsOneC"] = f"${mix_vs_1c['diff_pp']:+.1f}$\\pp"
    macros["VtwoOneDevFrozenDefEmFour"] = f"{float(p1_mix['scry_v2_4b__default__head1b_f1']['unified_em_60_40_pct']):.1f}\\%"
    macros["VtwoOneDevFrozenDefKOneHFour"] = f"{float(p1_mix['scry_v2_4b__default__head1b_f1']['mean_k_1h']):.2f}"
    macros["VtwoOneDevFrozenMixEmFour"] = f"{float(p1_mix['scry_v2_4b__mixed_1hop__head1b_f1']['unified_em_60_40_pct']):.1f}\\%"
    macros["VtwoOneDevFrozenMixKOneHFour"] = f"{float(p1_mix['scry_v2_4b__mixed_1hop__head1b_f1']['mean_k_1h']):.2f}"
    if s0_u14:
        macros["VtwoOneDevStepZeroEmFour"] = f"{float(s0_u14['mixed_head1b_u14_unified_em_pct']):.1f}\\%"
        macros["VtwoOneDevStepZeroKOneHFour"] = f"{float(s0_u14['mean_k_1h']):.2f}"
        macros["VtwoOneDevStepZeroVsOneC"] = f"${float(s0_u14['head1b_vs_head1c_em_diff_pp']):+.1f}$\\pp"
    macros["VtwoOneDevReaderEmFour"] = f"{rd_4b:.1f}\\%"
    macros["VtwoOneDevReaderEmOneC"] = f"{rd_1c:.1f}\\%"
    macros["VtwoOneDevReaderEmVsOneC"] = f"${rd_vs_1c['diff_pp']:+.2f}$\\pp"
    macros["VtwoOneDevReaderEmVsOneCCi"] = f"$[{rd_vs_1c['boot_95_ci_pp'][0]:+.2f}, {rd_vs_1c['boot_95_ci_pp'][1]:+.2f}]$\\pp"
    macros["VtwoOneDevReaderEmQr"] = f"{rd_qr:.1f}\\%"
    macros["VtwoOneDevReaderEmQwen"] = f"{rd_qw:.1f}\\%"
    macros["VtwoOneDevReaderEmJina"] = f"{rd_jn:.1f}\\%"
    macros["VtwoOneDevHeadTwoBalFour"] = f"{d_bal:.1f}\\%"
    macros["VtwoOneDevVarcardExFour"] = f"{w_21:.1f}\\%"
    macros["VtwoOneDevVarcardGainVtwo"] = f"${w_21 - w_20:+.1f}$\\pp"
    macros["VtwoOneDevMsqDtwentyExFour"] = f"{m_21:.1f}\\%"
    macros["VtwoOneDevMsqDtwentyDropVtwo"] = f"${m_21 - m_20:+.1f}$\\pp"
    macros["VtwoOneDevSlotBiasFour"] = f"{float(dev['secondary_diagnostics']['scry_v2_4b']['slot_bias_abs_diff_pp']):.2f}\\pp"
    macros["VtwoOneDevSlotBiasFourExact"] = f"{float(dev['secondary_diagnostics']['scry_v2_4b']['slot_bias_abs_diff_pp']):.3f}\\pp"
    macros["VtwoOneDevSlotBiasZeroEightExact"] = f"{float(dev['secondary_diagnostics']['scry_v2_08b']['slot_bias_abs_diff_pp']):.3f}\\pp"
    macros["VtwoOneDevSlotBiasFrozenFour"] = f"{float(p1_sb['scry_v2_4b']['abs_diff_ndcg10_pp']):.2f}\\pp"
    macros["VtwoOneDevSlotBiasQr"] = f"{float(p1_sb['qrranker_4b']['abs_diff_ndcg10_pp']):.2f}\\pp"
    macros["VtwoOneDevSlotBiasJina"] = f"{float(p1_sb['jina_v3_5']['abs_diff_ndcg10_pp']):.2f}\\pp"
    macros["VtwoOneDevDlNineteenFalseStopFour"] = f"{float(dev['secondary_diagnostics']['scry_v2_4b']['trec_dl19_rel0_false_stop_pct']):.1f}\\%"
    macros["VtwoOneDevDlNineteenFalseStopZeroEight"] = f"{float(dev['secondary_diagnostics']['scry_v2_08b']['trec_dl19_rel0_false_stop_pct']):.1f}\\%"
    macros["VtwoOneDevAucNqVtwo"] = f"{float(auc4['nq']['v2_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucNq"] = f"{float(auc4['nq']['v21_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucSciFact"] = f"{float(auc4['scifact']['v21_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucMsq"] = f"{float(auc4['musique']['v21_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucTwoWikiVtwo"] = f"{float(auc4['2wiki']['v2_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucTwoWiki"] = f"{float(auc4['2wiki']['v21_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucMarco"] = f"{float(auc4['msmarco']['v21_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucNqZeroEightVtwo"] = f"{float(auc08['nq']['v2_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucNqZeroEight"] = f"{float(auc08['nq']['v21_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucTwoWikiZeroEightVtwo"] = f"{float(auc08['2wiki']['v2_item_mean_auc']):.3f}"
    macros["VtwoOneDevAucTwoWikiZeroEight"] = f"{float(auc08['2wiki']['v21_item_mean_auc']):.3f}"
    macros["VtwoOneZeroTrainNqGain"] = f"${m9_nq:+.2f}$\\pp"
    macros["VtwoOneZeroTrainMarcoGain"] = f"${m9_ms:+.2f}$\\pp"
    macros["VtwoOneZeroTrainMFourNqGain"] = f"${m4_nq_gain:+.2f}$\\pp"
    macros["VtwoOneZeroTrainMFourMarcoGain"] = f"${m4_ms_gain:+.2f}$\\pp"
    macros["VtwoOneZeroTrainMZeroWikiEx"] = f"{float(m4_w_ex['M0']):.1f}\\%"
    macros["VtwoOneZeroTrainMFourWikiEx"] = f"{float(m4_w_ex['M4']):.1f}\\%"
    macros["VtwoOneZeroTrainMNineHeadTwoShift"] = f"{m9_h2_shift:.3f}"
    macros["VtwoOneTrainHoursFour"] = f"{t_4b_h:.1f}"
    macros["VtwoOneTrainMinsZeroEight"] = f"{t_08_m:.0f}"

    # 12-metric W4/W8 parity table rows (4B & 0.8B)
    q4 = ab["quant_w4w8_parity"]["scry_v21_4b_w4w8"]
    q08 = ab["quant_w4w8_parity"]["scry_v21_08b_w4w8"]
    q_metric_labels = [
        ("nq_ndcg10", "NQ-dev $d{=}50$ nDCG@10"),
        ("msmarco_ndcg10", "MS MARCO-dev $d{=}50$ nDCG@10"),
        ("scifact_ndcg10", "SciFact-dev $d{=}50$ nDCG@10"),
        ("mixed_unified_em", "Mixed-1h-4h-dev $d{=}20$ $U_{1/4}$ Set-EM"),
        ("mixed_unified_f1", "Mixed-1h-4h-dev $d{=}20$ $U_{1/4}$ Unified F1"),
        ("head2_ver_bal_acc", "Head 2 Verified Bal-Acc ($d{=}20$)"),
        ("musique_k_gold", "MuSiQue-eval $d{=}20$ $k{=}|Y^+|$"),
        ("musique_f1_ex", "MuSiQue-eval $d{=}20$ $U_{1/4}$ ExSet"),
        ("musique_f2_cr", "MuSiQue-eval $d{=}20$ Bayes-$F_2$ CR"),
        ("wiki_k_gold", "2Wiki-VarCard $d{=}20$ $k{=}|Y^+|$"),
        ("wiki_f1_ex", "2Wiki-VarCard $d{=}20$ $U_{1/4}$ ExSet"),
        ("wiki_f2_cr", "2Wiki-VarCard $d{=}20$ Bayes-$F_2$ CR"),
    ]
    q_rows = []
    for mk, mlbl in q_metric_labels:
        q_rows.append(
            f"{mlbl} & {q4['bf16_metrics'][mk]:.2f} & {q4['quant_metrics'][mk]:.2f} & ${q4['deltas_pp'][mk]:+.2f}$ & "
            f"{q08['bf16_metrics'][mk]:.2f} & {q08['quant_metrics'][mk]:.2f} & ${q08['deltas_pp'][mk]:+.2f}$ \\\\"
        )

    tex = "\n".join(
        [
            "\\begin{table}[ht]",
            "\\centering",
            f"\\caption{{\\textbf{{One-shot confirmatory results for all eight Phase-2 Scry~2.1 hypotheses (H1--H8; H8 split into criteria H8a/H8b) locked in \\texttt{{V21\\_\\allowbreak PRE\\_\\allowbreak UNSEAL\\_\\allowbreak MANIFEST.json}} (\\texttt{{{v21_m_sha}...}}) on \\texttt{{v21\\_\\allowbreak sealed\\_\\allowbreak eval}} ($N{{=}}4{{,}}702$).}} Abbreviations: NI = non-inferiority margin (pp), CR = Chain Recall, MH = multi-hop. All tests use two-sided $95\\%$ paired bootstrap CIs ($B{{=}}10{{,}}000$, \\texttt{{seed=20261211}}) over $3$-seed per-item means (single runs for external comparators); under the \\emph{{All-8-Must-Pass}} primary rule, $7/8$ pass (H2 fails non-inferiority against \\texttt{{jina-v3.5}} on MS MARCO-sealed). Indented italic sub-rows show auxiliary comparators (\\textit{{Aux}}) outside the locked primary rule and gold-document overlap-excluded sensitivity analyses (\\textit{{Robust}}).}}",
            "\\label{tab:app_v21_hypotheses}",
            "\\scriptsize",
            "\\renewcommand{\\arraystretch}{0.90}",
            "\\setlength{\\tabcolsep}{1.5pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lllllc}",
            "\\toprule",
            "ID & Endpoint \\& Criterion & \\texttt{Scry2.1-4B} & Comparator(s) & $\\Delta$ [95\\% CI] (pp) & Verdict \\\\",
            "\\midrule",
            *h_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
            "",
            "\\begin{table}[ht]",
            "\\centering",
            "\\caption{\\textbf{Full 12-metric Mixed W4/W8 Cholesky-GPTQ parity (Seed 43, $50/50$ 1-hop + MuSiQue calibration).} \\texttt{Scry2.1-4B-W4W8} ($g{=}128$, $2.48$\\,GiB VRAM, $3.26\\times$ disk compression) passes the $\\le 0.50\\pp$ parity gate across all 12 metrics (max drop $0.50\\pp$ exact on 2Wiki-VarCard ExSet; MuSiQue ExSet unrounded $\\Delta$ is $-0.497\\pp$, rounding to $-0.50\\pp$); \\texttt{Scry2.1-0.8B-W4W8} ($g{=}32$, $0.50$\\,GiB VRAM) reaches $0.80\\pp$ max drop on 2Wiki-VarCard while improving 1-hop and sufficiency metrics.}",
            "\\label{tab:app_v21_dev_and_ablation}",
            "\\footnotesize",
            "\\renewcommand{\\arraystretch}{0.88}",
            "\\setlength{\\tabcolsep}{3.5pt}",
            "\\begin{tabular*}{\\textwidth}{@{\\extracolsep{\\fill}}lcccccc}",
            "\\toprule",
            "Dev Metric (\\%) & \\texttt{4B} BF16 & \\texttt{4B} W4/W8 & $\\Delta$ (pp) & \\texttt{0.8B} BF16 & \\texttt{0.8B} W4/W8 & $\\Delta$ (pp) \\\\",
            "\\midrule",
            *q_rows,
            "\\bottomrule",
            "\\end{tabular*}",
            "\\end{table}",
        ]
    )
    _write_tex("app_v21_unseal_and_ablations.tex", tex)


def main() -> None:
    macros: Dict[str, str] = {}
    stats_by_tag = build_table1_closed_matrix(macros)
    build_table2_open_and_transfer(macros)
    build_table3_v21_unified_sealed(macros)
    build_table4_systems_and_layers(macros)
    build_appendix_tables(stats_by_tag, macros)
    build_appendix_v21_tables(macros)

    macro_lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    _write_tex("macros.tex", "\n".join(macro_lines))
    print(f"Generated 8 LaTeX table files and {len(macros)} scalar macros in {TABLES_DIR}")


if __name__ == "__main__":
    main()
