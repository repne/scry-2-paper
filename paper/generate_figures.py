#!/usr/bin/env python3
"""Generate publication vector PDF and PNG figures for Scry 2 from bundled artifacts."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

_PAPER_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PAPER_DIR.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from scry.artifacts import load_gold_answers, load_v2_bundle, load_v21_bundle, unpack_columnar_items
from scry.eval.metrics import compute_em_and_f1

FIG_DIR = _PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "font.size": 9.0,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.9,
        "xtick.labelsize": 8.1,
        "ytick.labelsize": 8.1,
        "legend.fontsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

C_NAVY = "#1B4F72"
C_TEAL = "#138D75"
C_ORANGE = "#D35400"
C_RED = "#B03A2E"
C_PURPLE = "#6C3483"
C_GRAY = "#5D6D7E"
C_LIGHT_GRAY = "#AAB7B8"


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=200)
    plt.close(fig)


_SOLO_LAT_ALIASES: dict[str, tuple[str, ...]] = {
    "scry_v1_rebal_08b_seed42": ("scry_v1_rebal_08b_seed42", "scry_v1_08b_seed42", "scry_v1_pub_08b_seed42"),
    "scry_v1_pub_08b_seed42": ("scry_v1_pub_08b_seed42", "scry_v1_08b_seed42", "scry_v1_rebal_08b_seed42"),
    "scry_v1_08b_seed42": ("scry_v1_08b_seed42", "scry_v1_pub_08b_seed42", "scry_v1_rebal_08b_seed42"),
}


def _solo_med(sp: Any, arm_k: str, depth_k: str) -> float:
    lats = sp.get_raw("solo_controller_latencies")
    resolved_k = next((k for k in _SOLO_LAT_ALIASES.get(arm_k, (arm_k,)) if k in lats), None)
    if resolved_k is None:
        raise KeyError(f"Could not resolve solo latency arm {arm_k!r} in {sorted(lats.keys())}")
    arms = lats[resolved_k]["arms"]
    for k, v in arms.items():
        if f"_{depth_k}_" in k:
            return float(v["med_ms"] if "med_ms" in v else v["summary"]["med_ms"])
    raise KeyError(f"{arm_k}/{depth_k}")


def _closed_mean(d_bnd: Any, dirs: Sequence[str], ds: str, field: str, min_hops: int = 1) -> float:
    vals = []
    for ad in dirs:
        rows = d_bnd.get_items(f"{ad}/{ds}")
        vals.append(100.0 * float(np.mean([int(x[field]) for x in rows if int(x["n_hops"]) >= min_hops])))
    return float(np.mean(vals))


def make_fig1_factorial_and_pareto() -> None:
    d20 = load_v2_bundle("closed_pool_d20")
    d50 = load_v2_bundle("closed_pool_d50")
    sp = load_v2_bundle("systems_probes")
    assert d20 and d50 and sp

    arms_2x2 = [
        ("Scry-0.8B (rebal)", [f"scry_v1_rebal_08b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1", C_LIGHT_GRAY),
        ("Scry2-0.8B", [f"scry_v2_08b_seed{s}" for s in (42, 43, 44)], "head1b_k_gold", "head1b_f1", C_TEAL),
        ("Ensemble-0.8B (eq-lat)", ["ensemble_08b_seed42"], "head1b_k_gold", "head1b_f1", C_ORANGE),
        ("Scry-4B", [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)], "head1a_k_gold", "head1a_tau_f1", "#5499C7"),
        ("Scry2-4B", [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)], "head1b_k_gold", "head1b_f1", C_NAVY),
    ]

    cats = [
        "MuSiQue $d=20$\n3-4h Recall",
        "MuSiQue $d=20$\nExact-Set (Bayes-$F_1$/$\\tau_{f1}$)",
        "MuSiQue $d=50$\n3-4h Recall",
        "2Wiki-VarCard\nExact-Set ($\\tau_{f1}$)",
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.1, 3.90), gridspec_kw={"width_ratios": [1.24, 1.0]})

    x = np.arange(len(cats))
    w = 0.156
    for idx, (lbl, dirs, kg_m, ex_m, col) in enumerate(arms_2x2):
        vals = [
            _closed_mean(d20, dirs, "musique_dev_eval_d20", f"chain_{kg_m}", min_hops=3),
            _closed_mean(d20, dirs, "musique_dev_eval_d20", f"exact_{ex_m}"),
            _closed_mean(d50, dirs, "musique_dev_eval_d50", f"chain_{kg_m}", min_hops=3),
            _closed_mean(d20, dirs, "2wiki_varcard_dev_d20", "exact_head1a_tau_f1"),
        ]
        offset = (idx - 2.0) * w
        bars = ax1.bar(x + offset, vals, width=w * 0.93, color=col, edgecolor="#222", lw=0.5, label=lbl)
        is_scry2 = idx in (1, 4)
        for c_i, (bx, v) in enumerate(zip(bars, vals)):
            x_pos = bx.get_x() + bx.get_width() / 2.0
            # Light vertical stagger only where three mid-bars sit within 2.5 pp (cluster 1) or two peaks sit close (cluster 3)
            y_pad = 1.1
            if c_i == 1 and idx == 2:
                y_pad = 4.2
            elif c_i == 0 and idx == 2:
                y_pad = 2.6
            elif c_i == 2 and idx == 2:
                y_pad = 2.6
            elif c_i == 3 and idx == 1:
                y_pad = 2.6
            ax1.text(
                x_pos,
                v + y_pad,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=5.6 if is_scry2 else 5.2,
                fontweight="bold" if is_scry2 else "normal",
                color=col if is_scry2 else "#34495E",
                zorder=6 if is_scry2 else 5,
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 108)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Accuracy / Recall (%)")
    ax1.set_title(r"(A) $2\times 2$ Factorial Matrix vs. Equal-Latency 0.8B Ensemble")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.93, fontsize=7.0, ncol=2)

    lp = sp.get_raw("v2_4b_layer_probe")
    lat_24l = float(lp["solo_latency_probes"]["scry_v2_4b_truncation_latency"]["24L"]["depths"]["d20"]["med_ms"])
    rec_24l = float(lp["truncated_heldout_eval"]["models"]["24L"]["musique_dev_eval_d20"]["summary"]["3_4_hop"]["k_gold_chain_pct"])

    pts = [
        ("bge-v2-m3", _solo_med(sp, "bge_v2_m3", "d20"), _closed_mean(d20, ["bge_v2_m3"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), C_GRAY, "o", 45, (4, -9)),
        ("jina-v3", _solo_med(sp, "jina_v3", "d20"), _closed_mean(d20, ["jina_v3"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), C_GRAY, "s", 45, (5, -4)),
        ("jina-v3.5", _solo_med(sp, "jina_v3_5", "d20"), _closed_mean(d20, ["jina_v3_5"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), C_GRAY, "^", 50, (5, 2)),
        ("Qwen3-Reranker-4B", _solo_med(sp, "qwen3_reranker_4b", "d20"), _closed_mean(d20, ["qwen3_reranker_4b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), C_GRAY, "v", 50, (-45, 7)),
        ("BlockRank-7B", _solo_med(sp, "blockrank_7b", "d20"), _closed_mean(d20, ["blockrank_7b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), C_RED, "X", 55, (-28, 7)),
        ("QRRanker-4B", _solo_med(sp, "qrranker_4b", "d20"), _closed_mean(d20, ["qrranker_4b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), C_ORANGE, "D", 55, (6, -6)),
        ("ReasonRank-7B", _solo_med(sp, "reasonrank_7b", "d20"), _closed_mean(d20, ["reasonrank_7b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), C_PURPLE, "P", 65, (-68, 7)),
        ("Scry-0.8B (rebal)", _solo_med(sp, "scry_v1_rebal_08b_seed42", "d20"), _closed_mean(d20, [f"scry_v1_rebal_08b_seed{s}" for s in (42, 43, 44)], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), "#5499C7", "o", 65, (-16, -13)),
        ("Scry-4B (causal)", _solo_med(sp, "scry_v1_4b_seed42", "d20"), _closed_mean(d20, [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), "#5499C7", "s", 60, (8, -10)),
        ("Scry2-0.8B", _solo_med(sp, "scry_v2_08b_seed42", "d20"), _closed_mean(d20, [f"scry_v2_08b_seed{s}" for s in (42, 43, 44)], "musique_dev_eval_d20", "chain_head1b_k_gold", 3), C_TEAL, "*", 170, (8, -6)),
        ("Scry2-4B-24L (S42)", lat_24l, rec_24l, "#1F618D", "D", 68, (-58, 10)),
        ("Scry2-4B (32L)", _solo_med(sp, "scry_v2_4b_seed42", "d20"), _closed_mean(d20, [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)], "musique_dev_eval_d20", "chain_head1b_k_gold", 3), C_NAVY, "*", 195, (8, 1)),
    ]

    pareto_x: list[float] = []
    pareto_y: list[float] = []
    best_ry = -1.0
    for lbl, lx, ry, *_ in sorted(pts, key=lambda t: t[1]):
        if lbl in ("ReasonRank-7B", "Scry2-4B-24L (S42)"):
            continue
        if ry > best_ry:
            pareto_x.append(lx)
            pareto_y.append(ry)
            best_ry = ry
    ax2.plot(pareto_x, pareto_y, "--", color=C_TEAL, lw=1.2, alpha=0.75, zorder=2, label="Zero-decode Pareto frontier (3-seed)")

    for lbl, lx, ry, col, mk, sz, (dx, dy) in pts:
        ax2.scatter([lx], [ry], marker=mk, s=sz, color=col, edgecolor="black", lw=0.6, zorder=5)
        fw = "bold" if lbl.startswith("Scry2") else "normal"
        ax2.annotate(
            lbl,
            xy=(lx, ry),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.8,
            fontweight=fw,
            color=col if fw == "bold" else "#2C3E50",
        )

    ax2.set_xscale("log")
    ax2.set_xlim(11, 11500)
    ax2.set_ylim(0, 90)
    ax2.set_xlabel(r"Solo Single-Query Latency at $d=20$ (ms, log scale, 600 W)")
    ax2.set_ylabel("MuSiQue 3-4-Hop Chain Recall (%)")
    ax2.set_title("(B) Latency vs. 3-4-Hop Recall Pareto Frontier")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, fontsize=7.2)

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig1_factorial_and_pareto")


def make_fig2_ablation_and_layers() -> None:
    d20 = load_v2_bundle("closed_pool_d20")
    sp = load_v2_bundle("systems_probes")
    assert d20 and sp

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.70), gridspec_kw={"width_ratios": [1.0, 1.12]})

    dir_specs = [
        ("jina-v3\n(0.6B)", ["jina_v3"], C_LIGHT_GRAY),
        ("jina-v3.5\n(0.6B)", ["jina_v3_5"], C_GRAY),
        ("Scry-0.8B\n(orig.)", [f"scry_v1_pub_08b_seed{s}" for s in (42, 43, 44)], C_ORANGE),
        ("QRRanker\n(4B)", ["qrranker_4b"], "#EB984E"),
        ("Scry-4B\n(causal)", [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)], "#5499C7"),
        ("Scry2-0.8B\n(cand-bi)", [f"scry_v2_08b_seed{s}" for s in (42, 43, 44)], C_TEAL),
        ("Scry2-4B\n(cand-bi)", [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)], C_NAVY),
    ]
    w2_gaps, msq_gaps = [], []
    for _, dirs, _ in dir_specs:
        wf, wr, mf, mr = [], [], [], []
        for ad in dirs:
            wi = d20.get_items(f"{ad}/2wiki_dev_d20")
            mi = d20.get_items(f"{ad}/musique_dev_eval_d20")
            wf.append(100.0 * float(np.mean([int(x["dir_oracle_forward_1a_k_gold"]) for x in wi])))
            wr.append(100.0 * float(np.mean([int(x["dir_oracle_reverse_1a_k_gold"]) for x in wi])))
            mf.append(100.0 * float(np.mean([int(x["dir_oracle_forward_1a_k_gold"]) for x in mi])))
            mr.append(100.0 * float(np.mean([int(x["dir_oracle_reverse_1a_k_gold"]) for x in mi])))
        w2_gaps.append(abs(float(np.mean(wf)) - float(np.mean(wr))))
        msq_gaps.append(abs(float(np.mean(mf)) - float(np.mean(mr))))

    x = np.arange(len(dir_specs))
    bw = 0.36
    b1 = ax1.bar(x - bw / 2, w2_gaps, width=bw, color=[c for _, _, c in dir_specs], edgecolor="#222", lw=0.5, label=r"Zero-Shot 2Wiki $|\mathrm{Fwd} - \mathrm{Rev}|$")
    b2 = ax1.bar(x + bw / 2, msq_gaps, width=bw, color="#D5DBDB", edgecolor="#444", lw=0.5, hatch="//", label=r"MuSiQue-eval $|\mathrm{Fwd} - \mathrm{Rev}|$")
    for bx, v in zip(b1, w2_gaps):
        ax1.text(bx.get_x() + bx.get_width() / 2.0, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold")
    for bx, v in zip(b2, msq_gaps):
        ax1.text(bx.get_x() + bx.get_width() / 2.0, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=5.8, color="#444")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for lbl, _, _ in dir_specs], fontsize=7.3)
    ax1.set_ylim(0, 35)
    ax1.set_ylabel("Single-Pass Directional Gap (pp, lower is better)")
    ax1.set_title("(A) Unmasking Candidate FullAttn Eliminates Order Bias")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.93, fontsize=7.2)

    lp_full = sp.get_raw("v2_4b_layer_probe")
    lp = lp_full["accuracy_probes"]
    layers = [f"L{r['layer_idx']}" for r in lp["raw_qk_gold_bridge_edge_auroc"]["all"]]
    auroc_mean = [float(r["mean_item_auroc_mean_head"]) for r in lp["raw_qk_gold_bridge_edge_auroc"]["all"]]
    auroc_4h = [float(r["mean_item_auroc_max_head"]) for r in lp["raw_qk_gold_bridge_edge_auroc"]["4_hop"]]
    w_share = [float(r["l1_share_pct"]) for r in lp["scry_heads_w_mass_by_layer"]["per_layer"]]
    lat_24l_d20 = float(lp_full["solo_latency_probes"]["scry_v2_4b_truncation_latency"]["24L"]["depths"]["d20"]["med_ms"])
    rec_24l_all = float(lp_full["truncated_heldout_eval"]["models"]["24L"]["musique_dev_eval_d20"]["summary"]["all"]["k_gold_chain_pct"])

    lx = np.arange(len(layers))
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.grid(False)
    ax2.set_zorder(ax2_r.get_zorder() + 1)
    ax2.patch.set_visible(False)

    ax2_r.bar(lx, w_share, width=0.45, color="#D6EAF8", alpha=0.85, edgecolor="#2E86C1", lw=0.6, label=r"Learned Readout $L_1$ Share (Head 1A, %)")
    ax2.plot(lx, auroc_mean, "-o", color=C_NAVY, lw=2.0, ms=5.5, label=r"Raw $Q K^\top$ Bridge AUROC (All, Mean-Head)")
    ax2.plot(lx, auroc_4h, "--s", color=C_TEAL, lw=1.7, ms=5.0, label=r"Raw $Q K^\top$ Bridge AUROC (4-Hop, Max-Head)")

    ax2.axhline(0.50, color="#7F8C8D", ls=":", lw=0.9, alpha=0.85, zorder=1)
    ax2.text(6.95, 0.506, "Random (0.50)", ha="right", va="bottom", fontsize=6.1, color="#566573")
    ax2.axvline(5.38, color=C_ORANGE, ls=":", lw=1.3)
    ax2.text(5.28, 0.72, f"24L cutoff\n({lat_24l_d20:.1f} ms, {rec_24l_all:.1f}% all-hop)", ha="right", va="bottom", fontsize=6.4, color=C_ORANGE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_ORANGE, lw=0.5, alpha=0.92))

    ax2.set_xticks(lx)
    ax2.set_xticklabels(layers)
    ax2.set_ylim(0.42, 0.98)
    ax2_r.set_ylim(0, 28)
    ax2.set_xlabel("Qwen3.5-4B Full-Attention Layer Index")
    ax2.set_ylabel("Cross-Candidate Gold-Bridge AUROC")
    ax2_r.set_ylabel(r"Learned Readout $L_1$ Share (%)", color="#2E86C1")
    ax2_r.tick_params(axis="y", colors="#2E86C1")

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="lower left", frameon=True, framealpha=0.93, fontsize=6.8)
    ax2.set_title("(B) Bridge Alignment Peaks at L15-L27 Before L31 Drop")

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig2_ablation_and_layers")


def make_fig3_v21_unified_sealed() -> None:
    sld = load_v21_bundle("v21_sealed")
    ab = load_v21_bundle("v21_ablations_and_systems")
    assert sld and ab

    d50 = sld["d50"]
    m_arms = sld["mixed_1h_4h_sealed"]["arms"]
    h2 = sld["head2_sufficiency"]
    sn1 = int(h2["n_ver_suff1"])
    mh = sld["multihop_sealed"]["arms"]
    lat5 = ab["stage5_latency_600w"]["arms"]

    def _h2_bal(arm: str) -> float:
        va = np.mean(h2["arms"][arm]["ver_acc"], axis=0)
        return 50.0 * (float(np.mean(va[:sn1])) + float(np.mean(va[sn1:])))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), gridspec_kw={"width_ratios": [1.18, 1.0]})

    cats = [
        "NQ 1-Hop\n($d{=}50$ nDCG@10)",
        "Mixed 1-4-Hop\nUnified Set-EM",
        "Head 2 Verified\nSufficiency Bal-Acc",
        "HotpotQA + 2Wiki\nMulti-Hop $k{=}|Y^+|$",
    ]
    arm_specs = [
        ("bge-v2-m3", "bge_v2_m3", "bge_v2_m3", "bge_v2_m3", "bge_v2_m3", "#D5D8DC", ".."),
        ("Qwen3-Rerank-4B", "qwen3_reranker_4b", "qwen3_reranker_4b", "qwen3_reranker_4b", "qwen3_reranker_4b", "#8E6C9E", None),
        ("jina-v3.5", "jina_v3_5", "jina_v3_5", "jina_v3_5", "jina_v3_5", "#CD6155", "//"),
        ("QRRanker-4B", "qrranker_4b", "qrranker_4b", "qrranker_4b", "qrranker_4b", C_ORANGE, None),
        ("Scry2.1-0.8B", "scry_v21_08b", "scry_v21_08b__head1b_f1", "scry_v21_08b", "scry_v21_08b__mixed_1hop", C_TEAL, None),
        ("Scry2.1-4B", "scry_v21_4b", "scry_v21_4b__head1b_f1", "scry_v21_4b", "scry_v21_4b__mixed_1hop", C_NAVY, None),
    ]

    x = np.arange(len(cats))
    w = 0.132
    for idx, (lbl, k_nq, k_mix, k_h2, k_mh, col, hatch) in enumerate(arm_specs):
        vals = [
            100.0 * float(np.mean(d50["nq_sealed_d50"]["arms"][k_nq]["ndcg10"])),
            100.0 * float(np.mean(m_arms[k_mix]["em"])),
            _h2_bal(k_h2),
            100.0 * float(np.mean(mh[k_mh]["k_gold"])),
        ]
        offs = (idx - 2.5) * w
        bars = ax1.bar(x + offs, vals, width=w, color=col, edgecolor="#222", lw=0.5, hatch=hatch, label=lbl)
        if idx == 5:
            for c_i, (b, v) in enumerate(zip(bars, vals)):
                # Extra lift on Cluster 3 so text sits cleanly above the Frozen Scry2-4B diamond
                y_pad = 5.2 if c_i == 3 else 1.4
                ax1.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + y_pad,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                    color=C_NAVY,
                )

    # Mark frozen Scry2-4B (default) centered on the Scry2.1-4B bar for NQ, Mixed, and Multi-Hop
    v2_ref_x = [x[0] + 2.5 * w, x[1] + 2.5 * w, x[3] + 2.5 * w]
    v2_ref_y = [
        100.0 * float(np.mean(d50["nq_sealed_d50"]["arms"]["scry_v2_4b"]["ndcg10"])),
        100.0 * float(np.mean(m_arms["scry_v2_4b__default"]["em"])),
        100.0 * float(np.mean(mh["scry_v2_4b__v2_default"]["k_gold"])),
    ]
    ax1.scatter(v2_ref_x, v2_ref_y, marker="D", s=26, color="white", edgecolor=C_RED, lw=1.25, zorder=6, label="Frozen Scry2-4B (default)")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=7.8)
    ax1.set_ylim(0, 120)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Sealed Score (%)")
    ax1.set_title(r"(A) Sealed Unified 1-4-Hop Routing (v21_sealed_eval, $N = 4{,}702$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4, ncol=2)

    # Panel B: 600W solo Single-Query latency vs. mean pool word count (log-log scale)
    xs_words = np.array([1.757, 4.301, 22.612])
    label_y_target = {
        "qwen3_reranker_4b": 4100.0,
        "jina_v3_5": 2350.0,
        "qrranker_4b": 1440.0,
        "scry_v21_4b_seed42": 840.0,
        "scry_v21_08b_seed42": 511.4,
        "bge_v2_m3": 151.0,
    }
    lat_series = [
        ("Qwen3-Rerank-4B (pairwise)", "qwen3_reranker_4b", "#8E6C9E", "--v", 1.7, 5.5),
        ("jina-v3.5 (0.6B, 11 FA)", "jina_v3_5", C_RED, "-^", 2.0, 6.2),
        ("QRRanker-4B (25L FA)", "qrranker_4b", C_ORANGE, "-D", 1.8, 7.6),
        ("Scry2.1-4B (32L hybrid, BF16)", "scry_v21_4b_seed42", C_NAVY, "-*", 2.4, 8.2),
        ("Scry2.1-0.8B (24L hybrid, BF16)", "scry_v21_08b_seed42", C_TEAL, "-*", 2.4, 8.8),
        ("bge-v2-m3 (0.6B XLM-R)", "bge_v2_m3", C_GRAY, ":o", 1.6, 5.0),
    ]
    for lbl, ak, col, sty, lw, ms in lat_series:
        ys = [float(lat5[ak]["d20"]), float(lat5[ak]["d50"]), float(lat5[ak]["d100"])]
        zord = 6 if ak == "scry_v21_4b_seed42" else (5 if ak in ("qrranker_4b", "scry_v21_08b_seed42") else 4)
        extra_kw: dict[str, Any] = {}
        if ak == "qrranker_4b":
            extra_kw = {"markeredgecolor": "white", "markeredgewidth": 0.9}
        elif ak == "scry_v21_4b_seed42":
            extra_kw = {"markeredgecolor": "white", "markeredgewidth": 0.5}
        ax2.plot(xs_words, ys, sty, color=col, lw=lw, ms=ms, label=lbl, zorder=zord, **extra_kw)
        end_lbl = f"{ys[-1]:,.0f} ms"
        if ak == "scry_v21_08b_seed42":
            end_lbl = f"{ys[-1]:.0f} ms ({lat5['jina_v3_5']['d100'] / ys[-1]:.1f}x vs jina)"
        elif ak == "scry_v21_4b_seed42":
            end_lbl = f"{ys[-1]:,.0f} ms (< jina & QR)"
        use_leader = ak in ("qwen3_reranker_4b", "jina_v3_5", "qrranker_4b", "scry_v21_4b_seed42")
        ax2.annotate(
            end_lbl,
            xy=(xs_words[-1], ys[-1]),
            xytext=(31.5 if use_leader else 27.5, label_y_target[ak]),
            textcoords="data",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.65, alpha=0.65) if use_leader else None,
            fontsize=6.4,
            fontweight="bold" if (ak.startswith("scry") or ak == "jina_v3_5") else "normal",
            color=col if (ak.startswith("scry") or ak == "jina_v3_5") else "#2C3E50",
            va="center",
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(xs_words)
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.set_xticklabels([
        "1.8K words\n($d{=}20$, NQ)",
        "4.3K words\n($d{=}50$, NQ)",
        "22.6K words\n($d{=}100$, SciFact)",
    ], fontsize=7.5)
    ax2.set_xlim(1.38, 128.0)
    ax2.set_ylim(14, 7800)
    ax2.set_xlabel("Mean Pool Word Count (log scale)", fontsize=8.0)
    ax2.set_ylabel("Solo Single-Query Latency (ms, log scale, 600 W)")
    ax2.set_title("(B) Latency vs. Pool Word Count (Log-Log, ~30K+ Tok)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.4)

    fig.tight_layout(w_pad=1.7)
    _save(fig, "fig3_v21_unified_sealed")


def make_fig4_systems_transfer() -> None:
    sp = load_v2_bundle("systems_probes")
    rt = load_v2_bundle("reader_transfer")
    gold = load_gold_answers()["musique_dev_eval"]
    assert sp and rt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.70), gridspec_kw={"width_ratios": [1.0, 1.12]})

    cb = sp.get_raw("v2_4b_layer_probe")["solo_latency_probes"]["component_breakdown"]
    bars_spec = [
        ("0.8B\n$d=20$", cb["scry_v2_08b"]["d20"]),
        ("0.8B\n$d=50$", cb["scry_v2_08b"]["d50"]),
        ("0.8B\n$d=100$", cb["scry_v2_08b"]["d100"]),
        ("4B\n$d=20$", cb["scry_v2_4b"]["d20"]),
        ("4B\n$d=50$", cb["scry_v2_4b"]["d50"]),
        ("4B\n$d=100$", cb["scry_v2_4b"]["d100"]),
    ]
    gdn_s = [float(r["gdn_layers_share_pct"]) for _, r in bars_spec]
    fa_s = [float(r["fullattn_layers_excl_atail_share_pct"]) for _, r in bars_spec]
    rd_only = [float(r["readout_total_share_pct"]) for _, r in bars_spec]
    emb_s = [float(r["embed_norm_mask_share_pct"]) for _, r in bars_spec]
    tot_ms = [float(r["uninstrumented_e2e"]["med_ms"]) for _, r in bars_spec]

    bx = np.arange(len(bars_spec))
    gdn_arr = np.array(gdn_s)
    fa_arr = np.array(fa_s)
    rd_arr = np.array(rd_only)
    ax1.bar(bx, gdn_s, width=0.55, color=C_NAVY, edgecolor="#222", lw=0.5, label="75% GDN Recurrent Layers")
    ax1.bar(bx, fa_s, width=0.55, bottom=gdn_arr, color=C_TEAL, edgecolor="#222", lw=0.5, label=r"25% FullAttn Layers (3-Zone $M_{\mathrm{bi}}$)")
    ax1.bar(bx, rd_only, width=0.55, bottom=gdn_arr + fa_arr, color=C_ORANGE, edgecolor="#222", lw=0.5, label=r"Readout ($A_{\mathrm{tail}}$ + LinkSetHead)")
    ax1.bar(bx, emb_s, width=0.55, bottom=gdn_arr + fa_arr + rd_arr, color="#F5B041", edgecolor="#222", lw=0.5, label="Embed / Norm / Mask")

    for i, ms in enumerate(tot_ms):
        ax1.text(i, 101.5, f"{ms:.0f} ms", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#2C3E50")

    ax1.set_xticks(bx)
    ax1.set_xticklabels([lbl for lbl, _ in bars_spec])
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Share of Controller GPU Time (%)")
    ax1.set_title(r"(A) Hybrid GDN, FullAttn, and Readout Share ($N=50$ Sweep)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.6)

    e2e_d50 = sp.get_raw("qwen4_35b_e2e_latency_d50_d100")["depths"]["d50"]
    e2e_arms = e2e_d50["arms"] if "arms" in e2e_d50 else e2e_d50

    def _em35(arm_keys: Sequence[str]) -> float:
        vals = []
        for ak in arm_keys:
            rows = rt.get_items(f"qwen4_35b_a3b/musique_dev_eval_d50/{ak}")
            vals.append(100.0 * float(np.mean([compute_em_and_f1(str(r["pred_ans"]), gold[str(r["item_id"])])[0] for r in rows])))
        return float(np.mean(vals))

    stuff_tok_d50 = float(e2e_arms["stuff_top50"]["mean_prompt_toks"])
    ms_stuff = float(e2e_arms["stuff_top50"]["e2e_ms"]["med_ms"])
    ms_qr = float(e2e_arms["qrranker_4b"]["e2e_ms"]["med_ms"])
    ms_ens = float(e2e_arms["ensemble_08b"]["e2e_ms"]["med_ms"])
    ms_08 = float(e2e_arms["scry_v2_08b"]["e2e_ms"]["med_ms"])
    ms_4b = float(e2e_arms["scry_v2_4b"]["e2e_ms"]["med_ms"])
    em_stuff = _em35(["stuff_top50"])
    em_4b = _em35([f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)])

    e2e_pts = [
        (f"stuff_top50\n({stuff_tok_d50:,.0f} tok)", ms_stuff, em_stuff, C_GRAY, "s", 75, (-56, -16)),
        (f"QRRanker-4B\n({ms_stuff / ms_qr:.2f}x faster)", ms_qr, _em35(["qrranker_4b_top4"]), C_ORANGE, "D", 70, (7, -14)),
        (f"Ensemble-0.8B\n({ms_stuff / ms_ens:.2f}x faster)", ms_ens, _em35(["ensemble_08b_seed42_f2"]), C_PURPLE, "^", 75, (7, -8)),
        (f"Scry2-0.8B\n({ms_stuff / ms_08:.2f}x faster)", ms_08, _em35([f"scry_v2_08b_seed{s}_f2" for s in (42, 43, 44)]), C_TEAL, "*", 190, (-12, 8)),
        (f"Scry2-4B\n({ms_stuff / ms_4b:.2f}x faster, {em_4b - em_stuff:+.1f} pp)", ms_4b, em_4b, C_NAVY, "*", 210, (12, -8)),
    ]

    for lbl, ms_x, em_y, col, mk, sz, (dx, dy) in e2e_pts:
        ax2.scatter([ms_x], [em_y], marker=mk, s=sz, color=col, edgecolor="black", lw=0.65, zorder=5)
        fw = "bold" if lbl.startswith("Scry2") else "normal"
        ax2.annotate(lbl, xy=(ms_x, em_y), xytext=(dx, dy), textcoords="offset points", fontsize=7.1, fontweight=fw, color=col if fw == "bold" else "#2C3E50")

    ax2.set_xlim(360, 1180)
    ax2.set_ylim(36, 57.5)
    ax2.set_xlabel(r"End-to-End Single-Query Latency at $d=50$ (ms, 600 W Solo)")
    ax2.set_ylabel("Frozen Qwen4-35B-A3B Exact Match (%)")
    ax2.set_title(r"(B) Qwen4-35B-A3B Speed-vs-Accuracy Trade-Off ($d=50$)")

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig4_systems_transfer")


def make_readme_figures() -> None:
    """Generate the top README hero dashboard (Scry 2 + 2.1 unified) and two secondary README summaries."""
    d20 = load_v2_bundle("closed_pool_d20")
    d50 = load_v2_bundle("closed_pool_d50")
    oc = load_v2_bundle("open_corpus")
    rt = load_v2_bundle("reader_transfer")
    sp = load_v2_bundle("systems_probes")
    sld = load_v21_bundle("v21_sealed")
    dev21 = load_v21_bundle("v21_dev")
    ab21 = load_v21_bundle("v21_ablations_and_systems")
    gold_msq = load_gold_answers()["musique_dev_eval"]
    assert d20 and d50 and oc and rt and sp and sld and dev21 and ab21

    c_navy = "#154360"
    c_blue = "#2E86C1"
    c_teal = "#117A65"
    c_mint = "#48C9B0"
    c_orange = "#D35400"
    c_red = "#B03A2E"
    c_purple = "#6C3483"
    c_gray = "#5D6D7E"
    c_lgray = "#AEB6BF"

    def oc_varcard_ex(dirs: Sequence[str], pol: str) -> float:
        vals = []
        for ad in dirs:
            doc = oc.get_raw(f"{ad}/oc_2wiki_varcard_bge_m3_t2_t3")
            rows = unpack_columnar_items(doc["items_by_round"]["t2"][pol], oc.shared_item_ids)
            vals.append(100.0 * float(np.mean([int(r["exact_set_em"]) for r in rows])))
        return float(np.mean(vals))

    def em_reader(reader_pref: str, arm_keys: Sequence[str]) -> tuple[float, float, float]:
        ems, toks, ks = [], [], []
        for ak in arm_keys:
            rows = rt.get_items(f"{reader_pref}/{ak}")
            ems.append(
                100.0
                * float(np.mean([compute_em_and_f1(str(r["pred_ans"]), gold_msq[str(r["item_id"])])[0] for r in rows]))
            )
            toks.extend(int(r["prompt_toks"]) for r in rows)
            ks.extend(int(r["selected_k"]) for r in rows)
        return float(np.mean(ems)), float(np.mean(toks)), float(np.mean(ks))

    e2e_d50_raw = sp.get_raw("qwen4_35b_e2e_latency_d50_d100")["depths"]["d50"]
    e2e_d50 = e2e_d50_raw["arms"] if "arms" in e2e_d50_raw else e2e_d50_raw
    e2e_d100_raw = sp.get_raw("qwen4_35b_e2e_latency_d50_d100")["depths"]["d100"]
    e2e_d100 = e2e_d100_raw["arms"] if "arms" in e2e_d100_raw else e2e_d100_raw

    v2_4b_dirs = [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)]
    v2_08b_dirs = [f"scry_v2_08b_seed{s}" for s in (42, 43, 44)]
    v1_08b_dirs = [f"scry_v1_pub_08b_seed{s}" for s in (42, 43, 44)]
    v1_4b_dirs = [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)]

    rr_d50_ms = _solo_med(sp, "reasonrank_7b", "d50")
    s08_d20_ms = _solo_med(sp, "scry_v2_08b_seed42", "d20")
    s08_d50_ms = _solo_med(sp, "scry_v2_08b_seed42", "d50")
    s4b_d50_rec = _closed_mean(d50, v2_4b_dirs, "musique_dev_eval_d50", "chain_head1b_k_gold", 3)
    s08_d50_rec = _closed_mean(d50, v2_08b_dirs, "musique_dev_eval_d50", "chain_head1b_k_gold", 3)
    v1_4b_d50_rec = _closed_mean(d50, v1_4b_dirs, "musique_dev_eval_d50", "chain_head1a_k_gold", 3)

    # Top README Hero: 3-panel Scry 2 + 2.1 unified overview
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(16.4, 5.15), gridspec_kw={"width_ratios": [1.18, 1.0, 1.08]}
    )

    sd50 = sld["d50"]
    sm_arms = sld["mixed_1h_4h_sealed"]["arms"]
    sh2 = sld["head2_sufficiency"]
    sn1 = int(sh2["n_ver_suff1"])
    smh = sld["multihop_sealed"]["arms"]

    def _sh2_bal(arm: str) -> float:
        va = np.mean(sh2["arms"][arm]["ver_acc"], axis=0)
        return 50.0 * (float(np.mean(va[:sn1])) + float(np.mean(va[sn1:])))

    hero_cats = [
        "NQ 1-Hop\n($d{=}50$ nDCG@10)",
        "Mixed 1-4-Hop\nUnified Set-EM",
        "Head 2 Verified\nSufficiency Bal.",
        "HotpotQA + 2Wiki\nMulti-Hop $k{=}|Y^+|$",
    ]
    hero_arms = [
        ("bge-v2-m3", "bge_v2_m3", "bge_v2_m3", "bge_v2_m3", "bge_v2_m3", "#D5D8DC", ".."),
        ("Qwen3-Rerank-4B", "qwen3_reranker_4b", "qwen3_reranker_4b", "qwen3_reranker_4b", "qwen3_reranker_4b", "#8E6C9E", None),
        ("jina-v3.5", "jina_v3_5", "jina_v3_5", "jina_v3_5", "jina_v3_5", "#CD6155", "//"),
        ("QRRanker-4B", "qrranker_4b", "qrranker_4b", "qrranker_4b", "qrranker_4b", c_orange, None),
        ("Scry2.1-0.8B (BF16, 3-seed)", "scry_v21_08b", "scry_v21_08b__head1b_f1", "scry_v21_08b", "scry_v21_08b__mixed_1hop", c_teal, None),
        ("Scry2.1-4B (BF16, 3-seed)", "scry_v21_4b", "scry_v21_4b__head1b_f1", "scry_v21_4b", "scry_v21_4b__mixed_1hop", c_navy, None),
    ]
    hx = np.arange(len(hero_cats))
    hw = 0.132
    for idx, (lbl, k_nq, k_mix, k_h2, k_mh, col, hatch) in enumerate(hero_arms):
        vals = [
            100.0 * float(np.mean(sd50["nq_sealed_d50"]["arms"][k_nq]["ndcg10"])),
            100.0 * float(np.mean(sm_arms[k_mix]["em"])),
            _sh2_bal(k_h2),
            100.0 * float(np.mean(smh[k_mh]["k_gold"])),
        ]
        offs = (idx - 2.5) * hw
        bars = ax1.bar(hx + offs, vals, width=hw, color=col, edgecolor="#222", lw=0.55, hatch=hatch, label=lbl)
        if idx == 5:
            for b, v in zip(bars, vals):
                ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=c_navy)

    ax1.set_xticks(hx)
    ax1.set_xticklabels(hero_cats, fontsize=9.0)
    ax1.tick_params(axis="y", labelsize=8.8)
    ax1.set_ylim(0, 120)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Sealed Holdout Score (%)", fontsize=9.5)
    ax1.set_title("(A) Sealed Unified 1-4-Hop Routing (N = 4,702, 1-Shot)", fontsize=10.5)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.6, ncol=2)

    # Panel B: 600W solo Single-Query latency vs. mean pool word count (log-log scale)
    lat5 = ab21["stage5_latency_600w"]["arms"]
    lx_words = np.array([1.757, 4.301, 22.612])
    hero_y_target = {
        "qwen3_reranker_4b": 4200.0,
        "jina_v3_5": 2400.0,
        "qrranker_4b": 1450.0,
        "scry_v21_4b_seed42": 850.0,
        "scry_v21_08b_seed42": 511.4,
        "bge_v2_m3": 151.0,
    }
    lat_specs = [
        ("Qwen3-Rerank-4B (pairwise)", "qwen3_reranker_4b", "#8E6C9E", "--v", 1.8, 5.8),
        ("jina-v3.5 (0.6B, 11 FA)", "jina_v3_5", c_red, "-^", 2.1, 6.5),
        ("QRRanker-4B (25L FA)", "qrranker_4b", c_orange, "-D", 1.9, 8.6),
        ("Scry2.1-4B (32L hybrid, BF16)", "scry_v21_4b_seed42", c_navy, "-*", 2.6, 9.2),
        ("Scry2.1-0.8B (24L hybrid, BF16)", "scry_v21_08b_seed42", c_teal, "-*", 2.6, 9.8),
        ("bge-v2-m3 (0.6B XLM-R)", "bge_v2_m3", c_gray, ":o", 1.7, 5.2),
    ]
    for lbl, ak, col, sty, lw, ms in lat_specs:
        ys = [float(lat5[ak]["d20"]), float(lat5[ak]["d50"]), float(lat5[ak]["d100"])]
        zord = 6 if ak == "scry_v21_4b_seed42" else (5 if ak in ("qrranker_4b", "scry_v21_08b_seed42") else 4)
        extra_kw_h: dict[str, Any] = {}
        if ak == "qrranker_4b":
            extra_kw_h = {"markeredgecolor": "white", "markeredgewidth": 1.0}
        elif ak == "scry_v21_4b_seed42":
            extra_kw_h = {"markeredgecolor": "white", "markeredgewidth": 0.5}
        ax2.plot(lx_words, ys, sty, color=col, lw=lw, ms=ms, label=lbl, zorder=zord, **extra_kw_h)
        txt = f"{ys[-1]:,.0f} ms"
        if ak == "scry_v21_08b_seed42":
            txt = f"{ys[-1]:.0f} ms\n({lat5['jina_v3_5']['d100'] / ys[-1]:.1f}x vs jina)"
        elif ak == "scry_v21_4b_seed42":
            txt = f"{ys[-1]:,.0f} ms\n(< jina & QR)"
        use_leader = ak in ("qwen3_reranker_4b", "jina_v3_5", "qrranker_4b", "scry_v21_4b_seed42")
        ax2.annotate(
            txt,
            xy=(lx_words[-1], ys[-1]),
            xytext=(31.5 if use_leader else 27.5, hero_y_target[ak]),
            textcoords="data",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.7, alpha=0.65) if use_leader else None,
            fontsize=7.8,
            fontweight="bold" if (ak.startswith("scry") or ak == "jina_v3_5") else "normal",
            color=col if (ak.startswith("scry") or ak == "jina_v3_5") else "#2C3E50",
            va="center",
        )
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(lx_words)
    ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax2.set_xticklabels(["1.8K words\n(d=20, NQ)", "4.3K words\n(d=50, NQ)", "22.6K words\n(d=100, SciFact)"], fontsize=8.8)
    ax2.tick_params(axis="y", labelsize=8.8)
    ax2.set_xlim(1.38, 128.0)
    ax2.set_ylim(14, 8200)
    ax2.set_xlabel("Mean Pool Word Count (log scale)", fontsize=9.2)
    ax2.set_ylabel("Solo Single-Query Latency (ms, log scale, 600 W)", fontsize=9.5)
    ax2.set_title("(B) Latency vs. Pool Word Count (Log-Log, ~30K+ Tok)", fontsize=10.5)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.8)

    # Panel C: Unified Mixed 1-4-Hop Frozen Reader EM (Qwen3.5-4B, N=835 NQ+MuSiQue dev)
    q_stuff, tok_stuff, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", ["stuff_top50"])
    q_qr, tok_qr, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", ["qrranker_4b_top4"])
    q_s08, tok_08, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", [f"scry_v2_08b_seed{s}_f2" for s in (42, 43, 44)])
    q_s4b, tok_4b, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", [f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)])
    q_ora, _, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", ["oracle_gold"])

    rd_dev = dev21["reader_em_dev"]
    mixed_rd_specs = [
        ("bge-v2-m3", "bge_v2_m3", "#D5D8DC", ".."),
        ("jina-v3.5", "jina_v3_5", "#CD6155", "//"),
        ("Qwen3-\nRerank-4B", "qwen3_reranker_4b", "#8E6C9E", None),
        ("QRRanker-\n4B", "qrranker_4b", c_orange, None),
        ("Scry2.1-\n0.8B", "scry_v21_08b__head1b_f1", c_teal, None),
        ("Scry2.1-\n4B", "scry_v21_4b__head1b_f1", c_navy, None),
    ]
    rx = np.arange(len(mixed_rd_specs))
    m_vals = [100.0 * float(np.mean(rd_dev[k]["primary_em"])) for _, k, _, _ in mixed_rd_specs]
    for i, (_lbl, _k, col, hatch) in enumerate(mixed_rd_specs):
        ax3.bar(rx[i], m_vals[i], width=0.62, color=col, edgecolor="#222", lw=0.6, hatch=hatch)
        ax3.text(
            rx[i],
            m_vals[i] + 1.0,
            f"{m_vals[i]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.4,
            fontweight="bold" if i >= 4 else "normal",
            color=col if i >= 4 else "#2C3E50",
        )

    gain_vs_qr = m_vals[5] - m_vals[3]
    gain_vs_jn = m_vals[5] - m_vals[1]
    ax3.annotate(
        f"{gain_vs_qr:+.1f} pp vs QRRanker-4B\n{gain_vs_jn:+.1f} pp vs jina-v3.5",
        xy=(4.68, m_vals[5] - 1.2),
        xytext=(1.65, 55.8),
        arrowprops=dict(arrowstyle="->", color=c_navy, lw=1.2),
        fontsize=8.2,
        fontweight="bold",
        color=c_navy,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=c_navy, lw=0.7, alpha=0.95),
    )

    ax3.set_xticks(rx)
    ax3.set_xticklabels([s[0] for s in mixed_rd_specs], fontsize=8.4)
    ax3.tick_params(axis="y", labelsize=8.8)
    ax3.set_ylim(0, 66.0)
    ax3.set_ylabel("Frozen Qwen3.5-4B Exact Match (%)", fontsize=9.5)
    ax3.set_title("(C) Mixed 1-4-Hop Reader EM (N = 835 NQ+MSQ Dev)", fontsize=10.5)

    ms_stuff_50 = float(e2e_d50["stuff_top50"]["e2e_ms"]["med_ms"])
    ms_qr_50 = float(e2e_d50["qrranker_4b"]["e2e_ms"]["med_ms"])
    ms_v1_4b_50 = float(e2e_d50["scry_v1_4b"]["e2e_ms"]["med_ms"])
    ms_s08_50 = float(e2e_d50["scry_v2_08b"]["e2e_ms"]["med_ms"])
    ms_s4b_50 = float(e2e_d50["scry_v2_4b"]["e2e_ms"]["med_ms"])
    spd50_qr = ms_stuff_50 / ms_qr_50
    spd50_v1_4b = ms_stuff_50 / ms_v1_4b_50
    spd50_08 = ms_stuff_50 / ms_s08_50
    spd50_4b = ms_stuff_50 / ms_s4b_50

    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIG_DIR / "readme_hero_v2.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.45), gridspec_kw={"width_ratios": [1.03, 1.08]})
    lbl_v1_4b = "Scry-4B (causal, 3-seed)"
    cliff_models = [
        ("Scry2-4B (3-seed)", _closed_mean(d20, v2_4b_dirs, "musique_dev_eval_d20", "chain_head1b_k_gold", 3), s4b_d50_rec, c_navy, "-*", 2.8, 10),
        (lbl_v1_4b, _closed_mean(d20, v1_4b_dirs, "musique_dev_eval_d20", "chain_head1a_k_gold", 3), v1_4b_d50_rec, "#1F618D", "--s", 2.0, 6.0),
        (f"Scry2-0.8B ({s08_d20_ms:.0f}/{s08_d50_ms:.0f} ms)", _closed_mean(d20, v2_08b_dirs, "musique_dev_eval_d20", "chain_head1b_k_gold", 3), s08_d50_rec, c_teal, "-*", 2.5, 9.5),
        ("Scry-0.8B (orig.)", _closed_mean(d20, v1_08b_dirs, "musique_dev_eval_d20", "chain_head1a_k_gold", 3), _closed_mean(d50, v1_08b_dirs, "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_blue, "-o", 1.8, 5.8),
        ("QRRanker-4B", _closed_mean(d20, ["qrranker_4b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), _closed_mean(d50, ["qrranker_4b"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_orange, "-D", 1.9, 6.2),
        (f"ReasonRank-7B ({rr_d50_ms / 1000.0:.1f}s CoT)", _closed_mean(d20, ["reasonrank_7b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), _closed_mean(d50, ["reasonrank_7b"], "musique_dev_eval_d50_panel200", "chain_head1a_k_gold", 3), c_purple, ":P", 1.7, 6.2),
        ("jina-reranker-v3.5 ('26)", _closed_mean(d20, ["jina_v3_5"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), _closed_mean(d50, ["jina_v3_5"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_gray, "-^", 1.6, 5.8),
        ("BlockRank-7B (NeurIPS '25)", _closed_mean(d20, ["blockrank_7b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), _closed_mean(d50, ["blockrank_7b"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_red, "-X", 1.5, 5.8),
    ]

    xs = [0, 1]
    left_dy = {"Scry2-4B (3-seed)": 0.6, lbl_v1_4b: -0.4}
    right_dy = {"Scry2-4B (3-seed)": 0.5, lbl_v1_4b: -0.4}
    for lbl, r20, r50, col, style, lw, ms in cliff_models:
        ax1.plot(xs, [r20, r50], style, color=col, lw=lw, ms=ms, label=lbl, zorder=4)
        ax1.text(-0.04, r20 + left_dy.get(lbl, 0.0), f"{r20:.1f}%", ha="right", va="center", fontsize=7.5, fontweight="bold" if "Scry2" in lbl else "normal", color=col)
        short = lbl.split(" (")[0] + (" (causal)" if lbl == lbl_v1_4b else "")
        ax1.text(1.04, r50 + right_dy.get(lbl, 0.0), f"{r50:.1f}%  {short}", ha="left", va="center", fontsize=7.7 if "Scry2" in lbl else 7.2, fontweight="bold" if "Scry2" in lbl else "normal", color=col)

    ax1.set_xticks([0, 1])
    ax1.set_xticklabels([r"$d = 20$ Passages" "\n(Standard Pool)", r"$d = 50$ Passages" "\n(2.5x Deeper Pool)"], fontweight="bold")
    ax1.set_xlim(-0.25, 1.65)
    ax1.set_ylim(-2, 85)
    ax1.set_ylabel("MuSiQue 3-4-Hop Chain Recall (%)")
    ax1.set_title(r"(A) Pool-Depth Recall Scaling ($d = 20 \to 50$, 3-Seed BF16)")

    q_v1_4b, tok_v14, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", [f"scry_v1_4b_seed{s}_dyn" for s in (42, 43, 44)])

    ax2.axvline(ms_stuff_50, color=c_gray, ls=":", lw=1.0, alpha=0.8)
    ax2.axhline(q_stuff, color=c_gray, ls=":", lw=1.0, alpha=0.8)
    ax2.axhline(q_ora, color=c_navy, ls="--", lw=1.1, alpha=0.8)
    ax2.text(310, q_ora + 0.6, f"Oracle Gold Ceiling ({q_ora:.1f}% EM)", fontsize=7.6, fontweight="bold", color=c_navy)

    quad_pts = [
        (f"stuff_top50\n{ms_stuff_50:.0f} ms | {tok_stuff:,.0f} tok | {q_stuff:.1f}%", ms_stuff_50, q_stuff, tok_stuff, c_gray, (-128, -28)),
        (f"QRRanker-4B\n{ms_qr_50:.0f} ms ({spd50_qr:.2f}x) | {q_qr:.1f}%", ms_qr_50, q_qr, tok_qr, c_orange, (12, -16)),
        (f"Scry-4B (causal)\n{ms_v1_4b_50:.0f} ms ({spd50_v1_4b:.2f}x) | {q_v1_4b:.1f}%", ms_v1_4b_50, q_v1_4b, tok_v14, c_blue, (14, -8)),
        (f"Scry2-0.8B (3-seed BF16)\n{ms_s08_50:.0f} ms ({spd50_08:.2f}x) | {q_s08:.1f}%", ms_s08_50, q_s08, tok_08, c_teal, (-56, 16)),
        (f"Scry2-4B (3-seed BF16)\n{ms_s4b_50:.0f} ms ({spd50_4b:.2f}x) | {q_s4b:.1f}% ({q_s4b - q_stuff:+.1f} pp)", ms_s4b_50, q_s4b, tok_4b, c_navy, (16, 4)),
    ]

    for lbl, mx, ey, tk, col, (dx, dy) in quad_pts:
        area = 55 + 0.085 * tk
        ax2.scatter([mx], [ey], s=area, color=col, alpha=0.90, edgecolor="black", lw=0.9, zorder=5)
        is_s2 = "Scry2" in lbl
        ax2.annotate(
            lbl, xy=(mx, ey), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.5 if is_s2 else 7.1, fontweight="bold" if is_s2 else "normal",
            color=col if is_s2 else "#2C3E50", zorder=7 if is_s2 else 5,
        )

    ax2.set_xlim(290, 1210)
    ax2.set_ylim(34.5, 62.0)
    ax2.set_xlabel(r"Solo End-to-End Latency: Sidecar + Qwen4-35B-A3B (ms, $d = 50$)")
    ax2.set_ylabel(r"Frozen Qwen4-35B-A3B Exact Match (%, $d = 50$)")
    ax2.set_title(r"(B) Qwen4-35B-A3B End-to-End Latency vs. Exact Match ($d = 50$)")

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "readme_cliff_and_quadrant.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    fig, (ax_bl, ax_br) = plt.subplots(1, 2, figsize=(13.2, 4.35), gridspec_kw={"width_ratios": [1.05, 1.0]})

    tok_d50_panel = float(e2e_d50["stuff_top50"]["mean_prompt_toks"])
    tok_d100_panel = float(e2e_d100["stuff_top100"]["mean_prompt_toks"])

    models_bl = ["jina-v3.5\n(0.6B)", "QRRanker-4B\n(25L FA)", "Scry-0.8B\n(Orig.)", "Scry-4B\n(Causal)", "Scry2-0.8B\n(Ours)", "Scry2-4B\n(Ours)"]
    oc_ex_vals = [
        oc_varcard_ex(["jina_v3_5"], "tau_f1_ext"),
        oc_varcard_ex(["qrranker_4b"], "tau_f1_ext"),
        oc_varcard_ex(v1_08b_dirs, "v1_tau_f1"),
        oc_varcard_ex(v1_4b_dirs, "v1_tau_f1"),
        oc_varcard_ex(v2_08b_dirs, "head1a_tau_f1"),
        oc_varcard_ex(v2_4b_dirs, "head1a_tau_f1"),
    ]
    msq_d50_vals = [
        _closed_mean(d50, ["jina_v3_5"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3),
        _closed_mean(d50, ["qrranker_4b"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3),
        _closed_mean(d50, v1_08b_dirs, "musique_dev_eval_d50", "chain_head1a_k_gold", 3),
        _closed_mean(d50, v1_4b_dirs, "musique_dev_eval_d50", "chain_head1a_k_gold", 3),
        s08_d50_rec,
        s4b_d50_rec,
    ]

    x_bl = np.arange(len(models_bl))
    w_bl = 0.36
    b_m = ax_bl.bar(x_bl - w_bl / 2, msq_d50_vals, width=w_bl, color=[c_lgray, c_orange, "#85C1E9", c_blue, c_teal, c_navy], edgecolor="#222", lw=0.6, label=r"MuSiQue $d=50$ 3-4h Recall (%)")
    b_o = ax_bl.bar(x_bl + w_bl / 2, oc_ex_vals, width=w_bl, color=["#D5D8DC", "#F5B041", "#AED6F1", "#5DADE2", c_mint, "#2874A6"], edgecolor="#222", lw=0.6, hatch="//", label="Open-Corpus 397K VarCard Exact-Set (%)")

    for b, v in zip(b_m, msq_d50_vals):
        ax_bl.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    for b, v in zip(b_o, oc_ex_vals):
        ax_bl.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.1, fontweight="bold", color="#1B4F72")

    ax_bl.set_xticks(x_bl)
    ax_bl.set_xticklabels(models_bl, fontsize=8.0)
    ax_bl.set_ylim(0, 84)
    ax_bl.set_ylabel("Accuracy / Chain Recall (%)")
    ax_bl.set_title("(A) Deep-Pool Recall & 397K-Passage Open-Corpus Exact-Set")
    ax_bl.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    sp_arms = [
        ("stuff_top50/100\n(No Routing)", 1.0, 1.0, tok_d50_panel, tok_d100_panel, c_lgray),
        ("QRRanker-4B\n(top-4)", float(e2e_d50["qrranker_4b"]["speedup_vs_stuff_med_x"]), float(e2e_d100["qrranker_4b"]["speedup_vs_stuff_med_x"]), float(e2e_d50["qrranker_4b"]["mean_prompt_toks"]), float(e2e_d100["qrranker_4b"]["mean_prompt_toks"]), c_orange),
        ("Scry2-4B\n(3-seed BF16)", float(e2e_d50["scry_v2_4b"]["speedup_vs_stuff_med_x"]), float(e2e_d100["scry_v2_4b"]["speedup_vs_stuff_med_x"]), float(e2e_d50["scry_v2_4b"]["mean_prompt_toks"]), float(e2e_d100["scry_v2_4b"]["mean_prompt_toks"]), c_navy),
        ("Scry2-0.8B\n(3-seed BF16)", float(e2e_d50["scry_v2_08b"]["speedup_vs_stuff_med_x"]), float(e2e_d100["scry_v2_08b"]["speedup_vs_stuff_med_x"]), float(e2e_d50["scry_v2_08b"]["mean_prompt_toks"]), float(e2e_d100["scry_v2_08b"]["mean_prompt_toks"]), c_teal),
    ]
    x_br = np.arange(len(sp_arms))
    w_br = 0.35
    b50 = ax_br.bar(x_br - w_br / 2, [a[1] for a in sp_arms], width=w_br, color=[a[5] for a in sp_arms], edgecolor="#222", lw=0.6, label=f"$d = 50$ E2E Speedup ({tok_d50_panel:,.0f} tok stuffed)")
    b100 = ax_br.bar(x_br + w_br / 2, [a[2] for a in sp_arms], width=w_br, color=[a[5] for a in sp_arms], alpha=0.72, edgecolor="#222", lw=0.6, hatch="//", label=f"$d = 100$ E2E Speedup ({tok_d100_panel:,.0f} tok stuffed)")

    for idx_a, (b_a, b_b, arm_t) in enumerate(zip(b50, b100, sp_arms)):
        ax_br.text(b_a.get_x() + b_a.get_width() / 2, arm_t[1] + 0.06, f"{arm_t[1]:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax_br.text(b_b.get_x() + b_b.get_width() / 2, arm_t[2] + 0.06, f"{arm_t[2]:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        lbl_tok = (
            f"{arm_t[3]:,.0f} / {arm_t[4]:,.0f} tok"
            if idx_a == 0
            else f"{arm_t[3]:.0f} / {arm_t[4]:.0f} tok\n({tok_d50_panel / arm_t[3]:.1f}x / {tok_d100_panel / arm_t[4]:.1f}x fewer)"
        )
        ax_br.text(
            x_br[idx_a], max(arm_t[1], arm_t[2]) + 0.32, lbl_tok, ha="center", va="bottom",
            fontsize=6.9, fontweight="bold", color=arm_t[5] if idx_a > 0 else "#444",
        )

    ax_br.axhline(1.0, color=c_gray, ls=":", lw=1.0)
    ax_br.set_xticks(x_br)
    ax_br.set_xticklabels([a[0] for a in sp_arms], fontsize=8.0)
    ax_br.set_ylim(0, 4.75)
    ax_br.set_ylabel("End-to-End Speedup vs. Context Stuffing (600 W Solo)")
    ax_br.set_title("(B) Qwen4-35B-A3B End-to-End Speedup & Prompt Compression")
    ax_br.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "readme_pipeline_and_proof.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig1_factorial_and_pareto()
    make_fig2_ablation_and_layers()
    make_fig3_v21_unified_sealed()
    make_fig4_systems_transfer()
    make_readme_figures()
    print(f"Generated 4 paper figures + 3 README figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
