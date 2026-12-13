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

from scry.artifacts import load_gold_answers, load_v2_bundle, unpack_columnar_items
from scry.config import get_pre_unseal_dir, sha256_file
from scry.eval.metrics import compute_em_and_f1
from scry.eval.v2_eval import paired_item_mean_ci, select_topk_indices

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
        ("\\texttt{Scry-0.8B} (orig.\\ sched, 3-seed)", "scry_v1_pub_08b", [f"scry_v1_pub_08b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1", "scry_v1_pub_08b_seed42"),
        ("\\texttt{Ensemble-0.8B} (Seed 42, $K{=}3/4/4$)", "ensemble_08b", ["ensemble_08b_seed42"], "head1b_k_gold", "head1b_f1", "ensemble_08b_seed42"),
        ("MIDRULE", "", [], "", "", ""),
        ("\\texttt{QRRanker-4B} (25L)", "qrranker_4b", ["qrranker_4b"], "head1a_k_gold", "head1a_tau_f1", "qrranker_4b"),
        ("\\texttt{jina-reranker-v3.5} (0.6B)", "jina_v3_5", ["jina_v3_5"], "head1a_k_gold", "head1a_tau_f1", "jina_v3_5"),
        ("\\texttt{jina-reranker-v3} (0.6B)", "jina_v3", ["jina_v3"], "head1a_k_gold", "head1a_tau_f1", "jina_v3"),
        ("\\texttt{Qwen3-Reranker-4B} (pairwise)", "qwen3_reranker_4b", ["qwen3_reranker_4b"], "head1a_k_gold", "head1a_tau_f1", "qwen3_reranker_4b"),
        ("\\texttt{bge-reranker-v2-m3} (0.6B)", "bge_v2_m3", ["bge_v2_m3"], "head1a_k_gold", "head1a_tau_f1", "bge_v2_m3"),
        ("\\texttt{BlockRank-7B} (L20 readout)", "blockrank_7b", ["blockrank_7b"], "head1a_k_gold", "head1a_tau_f1", "blockrank_7b"),
        ("\\texttt{ReasonRank-7B} (CoT decode)", "reasonrank_7b", ["reasonrank_7b"], "head1a_k_gold", "head1a_tau_f1", "reasonrank_7b"),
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
    best_vc_f1 = max(round(s["vc_ex"][0], 1) for s in stats_by_tag.values())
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
            c_vc = _b(f"{st['vc_ex'][0]:.1f}", round(st["vc_ex"][0], 1) == best_vc_f1)
        if tag == "reasonrank_7b":
            lat_s = f"{st['lat20'] / 1000.0:.1f}s / {st['lat50'] / 1000.0:.1f}s"
        else:
            s_l20 = _b(f"{st['lat20']:.1f}", round(st["lat20"], 1) == best_lat20)
            s_l50 = _b(f"{st['lat50']:.1f}", round(st["lat50"], 1) == best_lat50)
            lat_s = f"{s_l20} / {s_l50}"

        lbl_s = _b(label, tag in ("scry_v2_4b", "scry_v2_08b"))
        rows.append(
            f"{lbl_s} & {c_m34} & {c_mex} & {c_mall} & {c_d50} & {c_w2} & {c_gap} & {c_vc} & {lat_s} \\\\"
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
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{\\textbf{Closed-pool $2\\times 2$ factorial matrix and external reranker baselines.} "
            "Out-of-fold \\texttt{MuSiQue-eval} ($N{=}1{,}209$; $583$ $3\\text{--}4$-hop) at $d{=}20$ and $d{=}50$, "
            "out-of-domain \\texttt{2Wiki} ($N{=}1{,}000$), and out-of-domain \\texttt{2Wiki-VarCard} "
            "($N{=}1{,}000$: $500$ $|Y^+|{=}2$ + $500$ $|Y^+|{=}4$). All calibration parameters are fit on "
            "\\texttt{MuSiQue-tune} ($N{=}1{,}208$) only; external rerankers run from released checkpoints (\\texttt{QRRanker-4B} includes \\texttt{MuSiQue}; others off-the-shelf) with tune-fit $\\tau_{f1}^{\\text{ext}}$. "
            "For Scry~2 rows, \\texttt{VarCard Ex} reports \\texttt{LinkSetHead} \\texttt{bayes\\_f1} / marginal $\\tau_{f1}$ side by side. "
            "Bold indicates column best (lowest for $|\\text{Fwd}-\\text{Rev}|$ and solo latency). Latencies are $600\\,\\text{W}$ solo \\texttt{bs=1} medians. "
            "-- indicates directional gap not run on \\texttt{ReasonRank-7B} due to CoT decode cost. "
            "$^\\dagger$\\texttt{ReasonRank-7B} $d{=}50$ evaluated on an $N{=}200$ panel ($100$ $2$-hop + $100$ $3$-hop, reusing tune $d{=}20$ $\\tau_{f1}^{\\text{ext}}$; $0.0\\%$ Exact-Set).}",
            "\\label{tab:closed_matrix}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.0pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccccccc}",
            "\\toprule",
            "Controller & MSQ $d{=}20$ & MSQ $d{=}20$ & MSQ $d{=}20$ & MSQ $d{=}50$ & 2Wiki OOD & 2Wiki 1-Pass & VarCard OOD & Solo Latency \\\\",
            " & 3--4h $k{=}|Y^+|$ & Exact-Set & All $k{=}|Y^+|$ & 3--4h $k{=}|Y^+|$ & $k{=}|Y^+|$ & $|\\text{Fwd}-\\text{Rev}|$ (pp) & Exact-Set (\\%) & $d{=}20 / d{=}50$ (ms) \\\\",
            "\\midrule",
            *rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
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
        ("\\texttt{Scry-0.8B} (orig.\\ sched, 3-seed)", "scry_v1_pub_08b", [f"scry_v1_pub_08b_seed{s}" for s in (42, 43, 44)], False),
        ("\\texttt{QRRanker-4B}", "qrranker_4b", ["qrranker_4b"], False),
        ("\\texttt{jina-reranker-v3.5}", "jina_v3_5", ["jina_v3_5"], False),
        ("\\texttt{jina-v3.5} (\\texttt{Scry2-4B} S42 pools)", "qtransfer", ["jina_v3_5_scry4b_qtransfer"], False),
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
        ("\\texttt{Scry2-0.8B} (\\texttt{LinkSet bayes\\_f2}, 3-seed)", [f"scry_v2_08b_seed{s}_f2" for s in (42, 43, 44)], False),
        ("\\texttt{Scry-4B} (3-seed)", [f"scry_v1_4b_seed{s}_dyn" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-4B} (top-4, 3-seed)", [f"scry_v2_4b_seed{s}_top4" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-4B} (marginal $\\tau_{f1}$, 3-seed)", [f"scry_v2_4b_seed{s}_1a_tf1" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-4B} (\\texttt{LinkSet bayes\\_f1}, 3-seed)", [f"scry_v2_4b_seed{s}_f1" for s in (42, 43, 44)], False),
        ("\\texttt{Scry2-4B} (\\texttt{LinkSet bayes\\_f2}, 3-seed)", [f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)], True),
        ("Oracle gold passages", ["oracle_gold"], False),
    ]

    q35_st_res = _rt_metrics("qwen4_35b_a3b/musique_dev_eval_d50", ["stuff_top50"])
    assert q35_st_res is not None
    q35_stuff_all, _, q35_stuff_tok, _ = q35_st_res
    ll_st_res = _rt_metrics("llama31_8b/musique_dev_eval_d50", ["stuff_top50"])
    assert ll_st_res is not None
    ll_stuff_all = ll_st_res[0]
    rt_rows: List[str] = []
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
        b0, b1 = ("\\textbf{", "}") if is_best_non_oracle else ("", "")
        l_str = f"{b0}{l_res[0]:.1f} / {l_res[1]:.1f}{b1}" if l_res is not None else "--"
        rt_rows.append(
            f"{b0}{label}{b1} & {b0}{q_k:.2f}{b1} & {b0}{q_tok:.0f} ({comp:.1f}$\\times$){b1} & "
            f"{b0}{q_all:.1f} / {q_34:.1f}{b1} & {l_str} \\\\"
        )

    tex = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{\\textbf{Multi-anchor open-corpus search and $d{=}50$ frozen reader transfer.} "
            "\\textbf{Panel A:} Open-corpus retrieval ($K{=}20$ active pool cap) on \\texttt{2Wiki-VarCard} "
            "($397.1\\text{K}$ passages, $T{=}2$), reporting marginal $\\tau_{f1}$ / \\texttt{LinkSet bayes\\_f1} Exact-Set EM "
            "and \\texttt{LinkSet bayes\\_f2} / matched \\texttt{Top-4} Chain Recall separately, alongside single-chain "
            "\\texttt{2Wiki} ($398.4\\text{K}$, $T{=}2$ top-4 recall with ceiling in parentheses) and "
            "\\texttt{MuSiQue} ($102.0\\text{K}$, $T{=}3$: $3\\text{--}4$-hop top-4 recall over $N{=}583$ / all-hop $\\tau_{f1}$ Exact-Set over $N{=}1{,}209$; "
            f"on $3\\text{{--}}4$-hop alone, $\\tau_{{f1}}$ Exact-Set is ${msq_34_ex_by_tag['scry_v2_4b']:.1f}\\%$ for \\texttt{{Scry2-4B}} vs.\\ ${msq_34_ex_by_tag['scry_v1_4b']:.1f}\\%$ for \\texttt{{Scry-4B}}). "
            f"\\texttt{{jina-v3.5}} (\\texttt{{Scry2-4B}} S42 pools) reranks Seed-42 \\texttt{{Scry2-4B}} pools (${qtransfer_ceil_bge:.1f}\\%$ ceiling vs.\\ ${scry4b_ceil_bge:.1f}\\%$ $3$-seed mean); "
            "-- indicates policies or suites not applicable/evaluated. Bold indicates column best. "
            "\\textbf{Panel B:} Downstream Exact Match (All / $3\\text{--}4$-hop) on \\texttt{MuSiQue-eval} $d{=}50$ "
            "($N{=}1{,}209$) ahead of frozen \\texttt{Qwen4-35B-A3B} MoE and \\texttt{Llama-3.1-8B-Instruct} "
            "(bold marks best non-oracle router; -- marks policies evaluated on \\texttt{Qwen4-35B-A3B} only).}",
            "\\label{tab:open_transfer}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{3.8pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccccc}",
            "\\toprule",
            "\\multicolumn{8}{l}{\\textbf{Panel A: Multi-Round Open-Corpus Retrieval (Dense BGE-M3 and Lexical BM25)}} \\\\",
            "\\midrule",
            "Controller & VarCard BGE & VarCard BGE $T{=}2$ Ex & VarCard BGE $T{=}2$ Rec & VarCard BM25 & 2Wiki BGE & 2Wiki BM25 & MuSiQue BGE $T{=}3$ \\\\",
            " & $T{=}2$ Ceil (\\%) & $\\tau_{f1}$ / \\texttt{bayes\\_f1} (\\%) & \\texttt{bayes\\_f2} / Top-4 (\\%) & $T{=}2$ $\\tau_{f1}$ Ex (Ceil) & $T{=}2$ Top-4 (Ceil) & $T{=}2$ Top-4 (Ceil) & 3--4h Top-4 / All $\\tau_{f1}$ Ex \\\\",
            "\\midrule",
            *oc_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\vspace{4pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lcccc}",
            "\\toprule",
            "\\multicolumn{5}{l}{\\textbf{Panel B: Frozen Reader Routing on \\texttt{MuSiQue-eval} $d{=}50$ ($N{=}1{,}209$, Unmodified Reader Weights)}} \\\\",
            "\\midrule",
            "Routing Policy & Mean $\\bar{k}$ & Prompt Tokens (Comp.) & \\texttt{Qwen4-35B-A3B} EM (All / 3--4h) & \\texttt{Llama-3.1-8B} EM (All / 3--4h) \\\\",
            "\\midrule",
            *rt_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )
    _write_tex("table2_open_and_transfer.tex", tex)


def build_table3_systems_and_layers(macros: Dict[str, str]) -> None:
    sp = load_v2_bundle("systems_probes")
    d20 = load_v2_bundle("closed_pool_d20")
    assert sp and d20

    e2e = sp.get_raw("qwen4_35b_e2e_latency_d50_d100")["depths"]
    qp = sp.get_raw("v2_4b_w4w8_quant_parity")
    lp = sp.get_raw("v2_4b_layer_probe")
    tr_lat = lp["solo_latency_probes"]["scry_v2_4b_truncation_latency"]
    tr_ev = lp["truncated_heldout_eval"]
    tr_refs = tr_ev["reference_comparators"]
    qr_lat = sp.get_raw("solo_controller_latencies")["qrranker_4b"]["arms"]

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

    e2e_rows: List[str] = []
    for d_lbl, d_key, stuff_k in (("$d{=}50$", "d50", "stuff_top50"), ("$d{=}100$", "d100", "stuff_top100")):
        arms = e2e[d_key]["arms"] if "arms" in e2e[d_key] else e2e[d_key]
        st_med = float(arms[stuff_k]["e2e_ms"]["med_ms"])
        stuff_k_tex = stuff_k.replace("_", "\\_")
        for a_k, a_lbl, bold in (
            (stuff_k, f"\\texttt{{{stuff_k_tex}}} (no routing)", False),
            ("scry_v2_08b", "\\texttt{Scry2-0.8B} (24L, leaf-Flex)", True),
            ("scry_v2_4b", "\\texttt{Scry2-4B} (32L, leaf-Flex)", False),
            ("ensemble_08b", "\\texttt{Ensemble-0.8B} ($K_{\\text{ens}}{=}4$)", False),
            ("qrranker_4b", "\\texttt{QRRanker-4B} (25L, SDPA)", False),
        ):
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
            b0, b1 = ("\\textbf{", "}") if bold else ("", "")
            e2e_rows.append(
                f"{d_lbl} & {b0}{a_lbl}{b1} & {b0}{toks:.0f}{b1} & {b0}{r_ms:.1f}{b1} & "
                f"{b0}{a_ms:.1f}{b1} & {b0}{e_ms:.1f} ({p90:.0f}){b1} & {b0}{spd:.2f}$\\times${b1} \\\\"
            )
        if d_key == "d50":
            e2e_rows.append("\\midrule")

    tex = "\n".join(
        [
            "\\begin{table}[t]",
            "\\centering",
            "\\caption{\\textbf{End-to-end single-query latency ahead of \\texttt{Qwen4-35B-A3B}, layer-truncation probe, and $2.48$\\,GiB Mixed W4/W8 parity.} "
            "\\textbf{Panel A:} Stratified $N{=}200$ ($100$ $2$-hop + $100$ $3\\text{--}4$-hop) solo \\texttt{bs=1} timings at $600\\,\\text{W}$; "
            "\\texttt{E2E} sums per-item separately measured solo BF16 router and solo reader times (not co-resident serving). "
            "\\textbf{Panel B:} Held-out accuracy of Seed-42 \\texttt{Scry2-4B} truncated to $24$ or $28$ layers (no backbone retraining; "
            "\\texttt{LinkSetHead} bypassed, fitting $6$/$7$ per-layer weights + $3$ Platt scalars + $\\tau_{f1}$ on \\texttt{MuSiQue-tune}, plus a separate $d{=}50$ Platt refit; "
            f"Seed-42 $32\\text{{L}}$ \\texttt{{VarCard}} \\texttt{{bayes\\_f1}} is ${r_32['varcard_d20']['all_exact_pct']:.1f}\\%$) "
            "paired with $N{=}50$ \\texttt{MuSiQue-tune} sweep timings (all heads active), plus $32$-layer Cholesky-GPTQ Mixed W4/W8 ($g{=}128$) parity on \\texttt{MuSiQue-tune}.}",
            "\\label{tab:systems_layers}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.5pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llccccc}",
            "\\toprule",
            "\\multicolumn{7}{l}{\\textbf{Panel A: Single-Query (\\texttt{bs=1}) End-to-End Latency Ahead of \\texttt{Qwen4-35B-A3B} MoE ($600\\,\\text{W}$ Solo)}} \\\\",
            "\\midrule",
            "Pool & Arm & Prompt Toks & Router Med (ms) & Reader Med (ms) & E2E Med (P90, ms) & E2E Speedup \\\\",
            "\\midrule",
            *e2e_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "",
            "\\vspace{4pt}",
            "\\setlength{\\tabcolsep}{3.6pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "\\multicolumn{6}{l}{\\textbf{Panel B: \\texttt{Scry2-4B} Layer-Truncation Probe ($N{=}50$ Sweep Timings) and Mixed W4/W8 Quantization}} \\\\",
            "\\midrule",
            "Checkpoint Variant & Memory & Sweep $d{=}20 / 50 / 100$ & MSQ $d{=}20$ & MSQ $d{=}50$ & VarCard $d{=}20$ \\\\",
            " & (GiB) & Solo Latency (ms) & All / 3--4h & 3--4h & $k{=}|Y^+|$ / $\\tau_{f1}$ Ex \\\\",
            "\\midrule",
            f"\\texttt{{QRRanker-4B}} (25L FA) & 7.6 BF16 & "
            f"{_qr_ms('d20'):.1f} / {_qr_ms('d50'):.1f} / {_qr_ms('d100'):.1f} & "
            f"{r_qr['msq_d20']['all_kg_pct']:.1f} / {r_qr['msq_d20']['3_4h_kg_pct']:.1f} & "
            f"{r_qr['msq_d50']['3_4h_kg_pct']:.1f} & "
            f"{r_qr['varcard_d20']['all_kg_pct']:.1f} / {r_qr['varcard_d20']['all_exact_pct']:.1f} \\\\",
            f"\\texttt{{Scry2-4B-24L}} (6 FA, 18 GDN) & 5.9 BF16 & {_tr_lat_s('24L')} & "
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
            f"\\textbf{{\\texttt{{Scry2-4B-32L}} W4/W8}} ($g{{=}}{qp['group_size']}$) & "
            f"\\textbf{{{qp['quant_resident_vram_gib']:.2f}}} ({qp['quant_disk_gib']:.2f} disk) & "
            f"{qp['quant_latency']['med_ms']:.1f} ($d{{=}}20$; {qp['bf16_latency']['med_ms']:.1f} BF16) & "
            f"\\multicolumn{{3}}{{c}}{{Tune: ${qp['deltas_pp']['head1b_f1_exact_set_pct']:+.2f}\\pp$ Ex "
            f"(${qp['quant_metrics']['head1b_f1_exact_set_pct']:.1f}$ vs.\\ ${qp['bf16_metrics']['head1b_f1_exact_set_pct']:.1f}$), "
            f"${qp['deltas_pp']['head1b_f2_chain_pct']:+.2f}\\pp$ \\texttt{{bf2}} "
            f"(${qp['quant_metrics']['head1b_f2_chain_pct']:.1f}$ vs.\\ ${qp['bf16_metrics']['head1b_f2_chain_pct']:.1f}$)}} \\\\",
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )
    _write_tex("table3_systems_and_layers.tex", tex)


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
        comp = str(h["comparator_arm"]).replace("_", "\\_")
        verdict = "\\textbf{PASS}" if passed else "\\textbf{FAIL}"
        f_op_tex = f_op.replace("_", "\\_")
        c_op_tex = c_op.replace("_", "\\_")
        hyp_rows.append(
            f"\\texttt{{{h['id']}}} & {fam} & "
            f"\\texttt{{Scry2-4B}} (\\texttt{{{f_op_tex}}}: {ci['candidate_pct']:.1f}\\%) & "
            f"\\texttt{{{comp}}} (\\texttt{{{c_op_tex}}}: {ci['reference_pct']:.1f}\\%) & "
            f"${ci['diff_pp']:+.1f}$ $[{ci['boot_95_ci_pp'][0]:+.1f}, {ci['boot_95_ci_pp'][1]:+.1f}]$ & {verdict} \\\\"
        )
    n_total = len(hyps)
    pass_summary = f"all ${n_pass}/{n_total}$ pass." if n_pass == n_total else f"${n_pass}/{n_total}$ pass."

    tex = "\n".join(
        [
            "\\begin{table}[h]",
            "\\centering",
            "\\caption{\\textbf{Three-seed ($42, 43, 44$) closed-pool mean $\\pm$ SD across the $2\\times 2$ factorial cells.}}",
            "\\label{tab:app_per_seed}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.0pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{lccccc}",
            "\\toprule",
            "Arm & MSQ $d{=}20$ 3--4h (Seeds 42, 43, 44) & MSQ $d{=}20$ Ex & MSQ $d{=}50$ 3--4h & 2Wiki $d{=}20$ & VarCard $d{=}20$ Ex (Seeds 42, 43, 44) \\\\",
            "\\midrule",
            *per_seed_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
            "",
            "\\begin{table}[h]",
            "\\centering",
            f"\\caption{{\\textbf{{One-shot confirmatory results for all ten pre-registered hypotheses (\\texttt{{H1..H10}}) locked in \\texttt{{PRE\\_UNSEAL\\_MANIFEST.json}} (\\texttt{{{manifest_sha_short}...}}) on \\texttt{{sealed\\_v2\\_2wiki\\_varcard}} ($N{{=}}3{{,}}000$: $1{{,}}500$ $|Y^+|{{=}}2$ + $1{{,}}500$ $|Y^+|{{=}}4$).}} All ten tests evaluate two-sided $95\\%$ paired bootstrap CIs ($B{{=}}10{{,}}000$, \\texttt{{seed=20261211}}) over per-item $3$-seed means (single runs for external comparators) with zero \\texttt{{2Wiki}} calibration; in \\texttt{{H8}}, \\texttt{{jina\\_v3\\_5\\_scry4b\\_qtransfer}} reranks Seed-42 \\texttt{{Scry2-4B}} pools (${sv_qt_ceil:.1f}\\%$ ceiling vs.\\ ${sv_4b_ceil_mean:.1f}\\%$ $3$-seed mean, conservative for \\texttt{{H8}}); {pass_summary}}}",
            "\\label{tab:app_hypotheses}",
            "\\scriptsize",
            "\\setlength{\\tabcolsep}{4.0pt}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{llllcc}",
            "\\toprule",
            "ID & Endpoint & Focus Arm (Locked Policy: \\%) & Comparator Arm (Locked Policy: \\%) & $\\Delta$ [95\\% CI] (pp) & Verdict \\\\",
            "\\midrule",
            *hyp_rows,
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            "\\end{table}",
        ]
    )
    _write_tex("app_per_seed_and_manifest.tex", tex)


def main() -> None:
    macros: Dict[str, str] = {}
    stats_by_tag = build_table1_closed_matrix(macros)
    build_table2_open_and_transfer(macros)
    build_table3_systems_and_layers(macros)
    build_appendix_tables(stats_by_tag, macros)

    macro_lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
    _write_tex("macros.tex", "\n".join(macro_lines))
    print(f"Generated 4 LaTeX tables and {len(macros)} scalar macros in {TABLES_DIR}")


if __name__ == "__main__":
    main()
