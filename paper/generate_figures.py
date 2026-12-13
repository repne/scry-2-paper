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

from scry.artifacts import load_gold_answers, load_v2_bundle, unpack_columnar_items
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
        "MuSiQue $d=20$\nExact-Set (BF1/$\\tau_{f1}$)",
        "MuSiQue $d=50$\n3-4h Recall",
        "2Wiki-VarCard\nExact-Set ($\\tau_{f1}$)",
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.85), gridspec_kw={"width_ratios": [1.14, 1.0]})

    x = np.arange(len(cats))
    w = 0.155
    for idx, (lbl, dirs, kg_m, ex_m, col) in enumerate(arms_2x2):
        vals = [
            _closed_mean(d20, dirs, "musique_dev_eval_d20", f"chain_{kg_m}", min_hops=3),
            _closed_mean(d20, dirs, "musique_dev_eval_d20", f"exact_{ex_m}"),
            _closed_mean(d50, dirs, "musique_dev_eval_d50", f"chain_{kg_m}", min_hops=3),
            _closed_mean(d20, dirs, "2wiki_varcard_dev_d20", "exact_head1a_tau_f1"),
        ]
        offset = (idx - 2.0) * w
        bars = ax1.bar(x + offset, vals, width=w, color=col, edgecolor="#222", lw=0.5, label=lbl)
        if idx in (1, 4):
            for bx, v in zip(bars, vals):
                ax1.text(
                    bx.get_x() + bx.get_width() / 2.0,
                    v + 0.8,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    fontweight="bold",
                    color=col,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0, 102)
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
        ("Scry-0.8B", _solo_med(sp, "scry_v1_pub_08b_seed42", "d20"), _closed_mean(d20, [f"scry_v1_pub_08b_seed{s}" for s in (42, 43, 44)], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), "#5499C7", "o", 65, (-12, -13)),
        ("Scry-4B (causal)", _solo_med(sp, "scry_v1_4b_seed42", "d20"), _closed_mean(d20, [f"scry_v1_4b_seed{s}" for s in (42, 43, 44)], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), "#5499C7", "s", 60, (8, -10)),
        ("Scry2-0.8B", _solo_med(sp, "scry_v2_08b_seed42", "d20"), _closed_mean(d20, [f"scry_v2_08b_seed{s}" for s in (42, 43, 44)], "musique_dev_eval_d20", "chain_head1b_k_gold", 3), C_TEAL, "*", 170, (8, -6)),
        ("Scry2-4B-24L (S42)", lat_24l, rec_24l, "#1F618D", "D", 68, (-58, 10)),
        ("Scry2-4B (32L)", _solo_med(sp, "scry_v2_4b_seed42", "d20"), _closed_mean(d20, [f"scry_v2_4b_seed{s}" for s in (42, 43, 44)], "musique_dev_eval_d20", "chain_head1b_k_gold", 3), C_NAVY, "*", 195, (8, 1)),
    ]

    pareto_x: list[float] = []
    pareto_y: list[float] = []
    best_ry = -1.0
    for lbl, lx, ry, *_ in sorted(pts, key=lambda t: t[1]):
        if lbl == "ReasonRank-7B":
            continue
        if ry > best_ry:
            pareto_x.append(lx)
            pareto_y.append(ry)
            best_ry = ry
    ax2.plot(pareto_x, pareto_y, "--", color=C_TEAL, lw=1.2, alpha=0.75, zorder=2, label="Zero-decode Pareto frontier")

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
    ax2.set_xlabel(r"Solo bs=1 Latency at $d=20$ (ms, log scale, 600 W)")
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
    ax1.bar(x + bw / 2, msq_gaps, width=bw, color="#D5DBDB", edgecolor="#444", lw=0.5, hatch="//", label=r"MuSiQue-eval $|\mathrm{Fwd} - \mathrm{Rev}|$")
    for bx, v in zip(b1, w2_gaps):
        ax1.text(bx.get_x() + bx.get_width() / 2.0, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6.7, fontweight="bold")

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

    ax2_r.bar(lx, w_share, width=0.45, color="#D6EAF8", alpha=0.85, edgecolor="#5DADE2", lw=0.5, label=r"Learned ScryHeads $|w|$ Share (%)")
    ax2.plot(lx, auroc_mean, "-o", color=C_NAVY, lw=2.0, ms=5.5, label=r"Raw $Q K^\top$ Bridge AUROC (All, Mean-H)")
    ax2.plot(lx, auroc_4h, "--s", color=C_TEAL, lw=1.7, ms=5.0, label=r"Raw $Q K^\top$ Bridge AUROC (4-Hop, Max-H)")

    ax2.axvline(5.38, color=C_ORANGE, ls=":", lw=1.3)
    ax2.text(5.28, 0.72, f"24L cutoff\n({lat_24l_d20:.1f} ms, {rec_24l_all:.1f}% rec)", ha="right", va="bottom", fontsize=6.7, color=C_ORANGE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_ORANGE, lw=0.5, alpha=0.92))

    ax2.set_xticks(lx)
    ax2.set_xticklabels(layers)
    ax2.set_ylim(0.42, 0.98)
    ax2_r.set_ylim(0, 28)
    ax2.set_xlabel("Qwen3.5-4B Full-Attention Layer Index")
    ax2.set_ylabel("Cross-Candidate Gold-Bridge AUROC")
    ax2_r.set_ylabel(r"Learned Readout $L_1$ Share (%)", color="#1F618D")

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="lower left", frameon=True, framealpha=0.93, fontsize=6.8)
    ax2.set_title("(B) Bridge Alignment Peaks at L15-L27 Before L31 Drop")

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig2_ablation_and_layers")


def make_fig3_systems_transfer() -> None:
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

    stuff_tok_d50 = float(np.mean([int(r["prompt_toks"]) for r in rt.get_items("qwen4_35b_a3b/musique_dev_eval_d50/stuff_top50")]))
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
        (f"Scry2-4B\n({ms_stuff / ms_4b:.2f}x faster)", ms_4b, em_4b, C_NAVY, "*", 210, (-30, 10)),
    ]

    for lbl, ms_x, em_y, col, mk, sz, (dx, dy) in e2e_pts:
        ax2.scatter([ms_x], [em_y], marker=mk, s=sz, color=col, edgecolor="black", lw=0.65, zorder=5)
        fw = "bold" if lbl.startswith("Scry2") else "normal"
        ax2.annotate(lbl, xy=(ms_x, em_y), xytext=(dx, dy), textcoords="offset points", fontsize=7.1, fontweight=fw, color=col if fw == "bold" else "#2C3E50")

    ax2.annotate(
        f"{em_4b - em_stuff:+.1f} pp EM &\n{ms_stuff / ms_4b:.2f}x faster E2E",
        xy=(ms_4b, em_4b),
        xytext=(830, 50.5),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2),
        fontsize=7.1,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_NAVY, lw=0.6, alpha=0.92),
    )

    ax2.set_xlim(360, 1180)
    ax2.set_ylim(36, 57.5)
    ax2.set_xlabel(r"End-to-End Single-Query Latency at $d=50$ (ms, 600 W Solo)")
    ax2.set_ylabel("Frozen Qwen4-35B-A3B Exact Match (%)")
    ax2.set_title(r"(B) Qwen4-35B-A3B Speed-vs-Accuracy Trade-Off ($d=50$)")

    fig.tight_layout(w_pad=1.8)
    _save(fig, "fig3_systems_transfer")


def make_readme_figures() -> None:
    """Generate the top README hero dashboard and two secondary README visual summaries."""
    d20 = load_v2_bundle("closed_pool_d20")
    d50 = load_v2_bundle("closed_pool_d50")
    oc = load_v2_bundle("open_corpus")
    rt = load_v2_bundle("reader_transfer")
    sp = load_v2_bundle("systems_probes")
    gold_msq = load_gold_answers()["musique_dev_eval"]
    assert d20 and d50 and oc and rt and sp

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

    rr_d20_ms = _solo_med(sp, "reasonrank_7b", "d20")
    rr_d50_ms = _solo_med(sp, "reasonrank_7b", "d50")
    s08_d20_ms = _solo_med(sp, "scry_v2_08b_seed42", "d20")
    s08_d50_ms = _solo_med(sp, "scry_v2_08b_seed42", "d50")
    s4b_d20_ms = _solo_med(sp, "scry_v2_4b_seed42", "d20")
    s4b_d50_ms = _solo_med(sp, "scry_v2_4b_seed42", "d50")
    s08_d50_rec = _closed_mean(d50, v2_08b_dirs, "musique_dev_eval_d50", "chain_head1b_k_gold", 3)
    s4b_d50_rec = _closed_mean(d50, v2_4b_dirs, "musique_dev_eval_d50", "chain_head1b_k_gold", 3)
    v1_4b_d50_ms = _solo_med(sp, "scry_v1_4b_seed42", "d50")
    v1_4b_d50_rec = _closed_mean(d50, v1_4b_dirs, "musique_dev_eval_d50", "chain_head1a_k_gold", 3)

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(15.8, 4.75), gridspec_kw={"width_ratios": [1.08, 1.13, 1.05]}
    )

    pts_d50 = [
        ("bge-v2-m3", _solo_med(sp, "bge_v2_m3", "d50"), _closed_mean(d50, ["bge_v2_m3"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_gray, "o", 55, (7, -3)),
        ("jina-v3", _solo_med(sp, "jina_v3", "d50"), _closed_mean(d50, ["jina_v3"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_gray, "s", 55, (7, 2)),
        ("jina-v3.5", _solo_med(sp, "jina_v3_5", "d50"), _closed_mean(d50, ["jina_v3_5"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_gray, "^", 60, (7, -4)),
        ("BlockRank-7B", _solo_med(sp, "blockrank_7b", "d50"), _closed_mean(d50, ["blockrank_7b"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_red, "X", 65, (-28, 7)),
        ("Qwen3-4B", _solo_med(sp, "qwen3_reranker_4b", "d50"), _closed_mean(d50, ["qwen3_reranker_4b"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_gray, "v", 60, (-12, 7)),
        ("QRRanker-4B\n(MuSiQue-trained)", _solo_med(sp, "qrranker_4b", "d50"), _closed_mean(d50, ["qrranker_4b"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_orange, "D", 70, (8, -16)),
        (f"ReasonRank-7B\n({rr_d50_ms / 1000.0:.1f} s CoT)", rr_d50_ms, _closed_mean(d50, ["reasonrank_7b"], "musique_dev_eval_d50_panel200", "chain_head1a_k_gold", 3), c_purple, "P", 80, (-74, -22)),
        ("Scry-0.8B", _solo_med(sp, "scry_v1_pub_08b_seed42", "d50"), _closed_mean(d50, v1_08b_dirs, "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_blue, "o", 70, (8, -5)),
        ("Scry-4B (causal)", v1_4b_d50_ms, v1_4b_d50_rec, "#5499C7", "s", 68, (8, -12)),
        (f"Scry2-0.8B\n({s08_d50_ms:.0f} ms | {s08_d50_rec:.1f}%)", s08_d50_ms, s08_d50_rec, c_teal, "*", 220, (9, -8)),
        (f"Scry2-4B\n({s4b_d50_ms:.0f} ms | {s4b_d50_rec:.1f}%)", s4b_d50_ms, s4b_d50_rec, c_navy, "*", 260, (10, -4)),
    ]

    px: list[float] = []
    py: list[float] = []
    best_ry50 = -1.0
    for lbl, lx, ry, *_ in sorted(pts_d50, key=lambda t: t[1]):
        if lbl.startswith("ReasonRank"):
            continue
        if ry > best_ry50:
            px.append(lx)
            py.append(ry)
            best_ry50 = ry
    ax1.plot(px, py, "--", color=c_teal, lw=1.4, alpha=0.8, zorder=2, label="Zero-decode Pareto frontier")

    for lbl, lx, ry, col, mk, sz, (dx, dy) in pts_d50:
        ax1.scatter([lx], [ry], marker=mk, s=sz, color=col, edgecolor="black", lw=0.7, zorder=5)
        is_s2 = lbl.startswith("Scry2")
        ax1.annotate(
            lbl, xy=(lx, ry), xytext=(dx, dy), textcoords="offset points",
            fontsize=7.5 if is_s2 else 7.0, fontweight="bold" if is_s2 else "normal",
            color=col if is_s2 else "#2C3E50",
        )

    ax1.set_xscale("log")
    ax1.set_xlim(22, 68000)
    ax1.set_ylim(0, 76)
    ax1.set_xlabel(r"Solo bs=1 Latency at $d = 50$ (ms, log scale, 600 W)")
    ax1.set_ylabel("3-4-Hop Chain Recall (%)")
    ax1.set_title(r"(A) Deep-Pool 3-4-Hop Recall vs. Latency ($d = 50$)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=7.0)

    regimes = [
        "MuSiQue 3-4h\nRecall ($d=20$)",
        "2Wiki-VarCard\nOOD Exact-Set",
        "Open-Corpus 397K\n2-Round Exact ($\\tau_{f1}$)",
    ]
    vc_08b_bf1 = _closed_mean(d20, v2_08b_dirs, "2wiki_varcard_dev_d20", "exact_head1b_f1")
    vc_08b_tf1 = _closed_mean(d20, v2_08b_dirs, "2wiki_varcard_dev_d20", "exact_head1a_tau_f1")
    vc_4b_bf1 = _closed_mean(d20, v2_4b_dirs, "2wiki_varcard_dev_d20", "exact_head1b_f1")
    vc_4b_tf1 = _closed_mean(d20, v2_4b_dirs, "2wiki_varcard_dev_d20", "exact_head1a_tau_f1")

    comp_specs = [
        ("jina-v3.5 (0.6B)", c_lgray, [
            _closed_mean(d20, ["jina_v3_5"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3),
            _closed_mean(d20, ["jina_v3_5"], "2wiki_varcard_dev_d20", "exact_head1a_tau_f1"),
            oc_varcard_ex(["jina_v3_5"], "tau_f1_ext"),
        ]),
        ("ReasonRank-7B (CoT)", c_purple, [
            _closed_mean(d20, ["reasonrank_7b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3),
            _closed_mean(d20, ["reasonrank_7b"], "2wiki_varcard_dev_d20", "exact_head1a_tau_f1"),
            0.0,
        ]),
        ("QRRanker-4B (EMNLP '26)", c_orange, [
            _closed_mean(d20, ["qrranker_4b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3),
            _closed_mean(d20, ["qrranker_4b"], "2wiki_varcard_dev_d20", "exact_head1a_tau_f1"),
            oc_varcard_ex(["qrranker_4b"], "tau_f1_ext"),
        ]),
        (f"Scry2-0.8B (3-seed BF16, {s08_d20_ms:.0f} ms)", c_teal, [
            _closed_mean(d20, v2_08b_dirs, "musique_dev_eval_d20", "chain_head1b_k_gold", 3),
            vc_08b_bf1,
            oc_varcard_ex(v2_08b_dirs, "head1a_tau_f1"),
        ]),
        (f"Scry2-4B (3-seed BF16, {s4b_d20_ms:.0f} ms)", c_navy, [
            _closed_mean(d20, v2_4b_dirs, "musique_dev_eval_d20", "chain_head1b_k_gold", 3),
            vc_4b_bf1,
            oc_varcard_ex(v2_4b_dirs, "head1a_tau_f1"),
        ]),
    ]

    y_pos = np.arange(len(regimes))
    bh = 0.152
    for idx, (lbl, col, vals) in enumerate(comp_specs):
        offs = (idx - 2.0) * bh
        bars = ax2.barh(y_pos + offs, vals, height=bh, color=col, edgecolor="#222", lw=0.55, label=lbl)
        if idx == 3:
            ax2.barh(y_pos[1] + offs, vc_08b_tf1 - vc_08b_bf1, left=vc_08b_bf1, height=bh, color=c_mint, alpha=0.55, edgecolor=col, lw=0.7, hatch="//")
        elif idx == 4:
            ax2.barh(y_pos[1] + offs, vc_4b_tf1 - vc_4b_bf1, left=vc_4b_bf1, height=bh, color="#85C1E9", alpha=0.60, edgecolor=col, lw=0.7, hatch="//")
        for j, (b, v) in enumerate(zip(bars, vals)):
            if v <= 0.1:
                ax2.text(1.2, b.get_y() + b.get_height() / 2.0, f"n/a ({rr_d20_ms / 1000.0:.1f}s/pass)", va="center", fontsize=6.5, color=c_purple, style="italic")
            elif j == 1 and idx in (3, 4):
                tf1_v = vc_08b_tf1 if idx == 3 else vc_4b_tf1
                ax2.text(
                    tf1_v + 1.0, b.get_y() + b.get_height() / 2.0,
                    f"{v:.1f} / {tf1_v:.1f}% ($\\tau_{{f1}}$)",
                    va="center", fontsize=6.9, fontweight="bold", color=col,
                )
            elif idx >= 2 or j == 2:
                ax2.text(
                    v + 1.0, b.get_y() + b.get_height() / 2.0, f"{v:.1f}%",
                    va="center", fontsize=7.2 if idx >= 3 else 6.7,
                    fontweight="bold" if idx >= 3 else "normal",
                    color=col if idx >= 3 else "#333",
                )

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(regimes, fontweight="bold", fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 146)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Score (%, Zero 2Wiki Training or Tuning)")
    ax2.set_title("(B) Multi-Hop Reranker Comparison")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=6.8)

    q_stuff, tok_stuff, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", ["stuff_top50"])
    q_qr, tok_qr, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", ["qrranker_4b_top4"])
    q_s08, tok_08, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", [f"scry_v2_08b_seed{s}_f2" for s in (42, 43, 44)])
    q_s4b, tok_4b, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", [f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)])
    q_ora, _, _ = em_reader("qwen4_35b_a3b/musique_dev_eval_d50", ["oracle_gold"])

    l_stuff, _, _ = em_reader("llama31_8b/musique_dev_eval_d50", ["stuff_top50"])
    l_qr, _, _ = em_reader("llama31_8b/musique_dev_eval_d50", ["qrranker_4b_top4"])
    l_s08, _, _ = em_reader("llama31_8b/musique_dev_eval_d50", [f"scry_v2_08b_seed{s}_f2" for s in (42, 43, 44)])
    l_s4b, _, _ = em_reader("llama31_8b/musique_dev_eval_d50", [f"scry_v2_4b_seed{s}_f2" for s in (42, 43, 44)])
    l_ora, _, _ = em_reader("llama31_8b/musique_dev_eval_d50", ["oracle_gold"])

    ms_stuff_50 = float(e2e_d50["stuff_top50"]["e2e_ms"]["med_ms"])
    ms_qr_50 = float(e2e_d50["qrranker_4b"]["e2e_ms"]["med_ms"])
    ms_v1_4b_50 = float(e2e_d50["scry_v1_4b"]["e2e_ms"]["med_ms"])
    ms_s08_50 = float(e2e_d50["scry_v2_08b"]["e2e_ms"]["med_ms"])
    ms_s4b_50 = float(e2e_d50["scry_v2_4b"]["e2e_ms"]["med_ms"])
    spd50_qr = ms_stuff_50 / ms_qr_50
    spd50_v1_4b = ms_stuff_50 / ms_v1_4b_50
    spd50_08 = ms_stuff_50 / ms_s08_50
    spd50_4b = ms_stuff_50 / ms_s4b_50

    routers = [
        f"Stuff all 50\n({tok_stuff:,.0f} tok | 1.0x)",
        f"+ QRRanker-4B\n({tok_qr:,.0f} tok | {spd50_qr:.2f}x)",
        f"+ Scry2-0.8B\n({tok_08:,.0f} tok | {spd50_08:.2f}x)",
        f"+ Scry2-4B\n({tok_4b:,.0f} tok | {spd50_4b:.2f}x)",
    ]
    rx = np.arange(len(routers))
    rw = 0.34
    q_vals = [q_stuff, q_qr, q_s08, q_s4b]
    l_vals = [l_stuff, l_qr, l_s08, l_s4b]

    bq = ax3.bar(rx - rw / 2, q_vals, width=rw, color=[c_lgray, c_orange, c_teal, c_navy], edgecolor="#222", lw=0.6, label="Qwen4-35B-A3B EM")
    bl = ax3.bar(rx + rw / 2, l_vals, width=rw, color=["#D5D8DC", "#F5B041", c_mint, c_blue], edgecolor="#222", lw=0.6, hatch="//", label="Llama-3.1-8B EM")

    ax3.axhline(q_ora, color=c_navy, ls="--", lw=1.1, alpha=0.8)
    ax3.text(-0.38, q_ora + 0.8, f"Qwen4-35B Oracle Gold ({q_ora:.1f}%)", fontsize=7.2, color=c_navy, fontweight="bold")
    ax3.axhline(l_ora, color=c_blue, ls=":", lw=1.1, alpha=0.85)
    ax3.text(-0.38, l_ora + 0.7, f"Llama-3.1-8B Oracle ({l_ora:.1f}%)", fontsize=7.0, color=c_blue, fontweight="bold")

    for bx_bar, v in zip(bq, q_vals):
        ax3.text(bx_bar.get_x() + bx_bar.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color="#1B2631")
    for bx_bar, v in zip(bl, l_vals):
        ax3.text(bx_bar.get_x() + bx_bar.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#2E4053")

    ax3.set_xticks(rx)
    ax3.set_xticklabels(routers, fontsize=7.6)
    ax3.set_ylim(0, 66.5)
    ax3.set_ylabel("Downstream Frozen Reader Exact Match (%)")
    ax3.set_title(r"(C) Frozen Reader Exact Match (MuSiQue $d = 50$)")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.3)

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
        ("QRRanker-4B (EMNLP '26)", _closed_mean(d20, ["qrranker_4b"], "musique_dev_eval_d20", "chain_head1a_k_gold", 3), _closed_mean(d50, ["qrranker_4b"], "musique_dev_eval_d50", "chain_head1a_k_gold", 3), c_orange, "-D", 1.9, 6.2),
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
    tok_d100_08 = float(e2e_d100["scry_v2_08b"]["mean_prompt_toks"])

    models_bl = ["jina-v3.5\n(0.6B)", "QRRanker-4B\n(EMNLP '26)", "Scry-0.8B\n(Orig.)", "Scry-4B\n(Causal)", "Scry2-0.8B\n(Ours)", "Scry2-4B\n(Ours)"]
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

    q_stuff_em = q_stuff
    sp_arms = [
        ("stuff_top50/100\n(No Routing)", 1.0, 1.0, q_stuff_em, c_lgray),
        ("QRRanker-4B\n(top-4)", float(e2e_d50["qrranker_4b"]["speedup_vs_stuff_med_x"]), float(e2e_d100["qrranker_4b"]["speedup_vs_stuff_med_x"]), q_qr, c_orange),
        ("Scry2-4B\n(3-seed BF16)", float(e2e_d50["scry_v2_4b"]["speedup_vs_stuff_med_x"]), float(e2e_d100["scry_v2_4b"]["speedup_vs_stuff_med_x"]), q_s4b, c_navy),
        (f"Scry2-0.8B\n(3-seed BF16, {s08_d20_ms:.0f} ms)", float(e2e_d50["scry_v2_08b"]["speedup_vs_stuff_med_x"]), float(e2e_d100["scry_v2_08b"]["speedup_vs_stuff_med_x"]), q_s08, c_teal),
    ]
    x_br = np.arange(len(sp_arms))
    w_br = 0.35
    b50 = ax_br.bar(x_br - w_br / 2, [a[1] for a in sp_arms], width=w_br, color=[a[4] for a in sp_arms], edgecolor="#222", lw=0.6, label=f"$d = 50$ E2E Speedup ({tok_d50_panel:,.0f} -> ~{tok_4b:.0f} tok)")
    b100 = ax_br.bar(x_br + w_br / 2, [a[2] for a in sp_arms], width=w_br, color=[a[4] for a in sp_arms], alpha=0.72, edgecolor="#222", lw=0.6, hatch="//", label=f"$d = 100$ E2E Speedup ({tok_d100_panel:,.0f} -> ~{tok_d100_08:.0f} tok)")

    for idx_a, (b_a, b_b, arm_t) in enumerate(zip(b50, b100, sp_arms)):
        ax_br.text(b_a.get_x() + b_a.get_width() / 2, arm_t[1] + 0.06, f"{arm_t[1]:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax_br.text(b_b.get_x() + b_b.get_width() / 2, arm_t[2] + 0.06, f"{arm_t[2]:.2f}x", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        gain = arm_t[3] - q_stuff_em
        lbl_em = f"{arm_t[3]:.1f}% EM" if idx_a == 0 else f"{arm_t[3]:.1f}% EM ({gain:+.1f} pp)"
        ax_br.text(
            x_br[idx_a], max(arm_t[1], arm_t[2]) + 0.34, lbl_em, ha="center", va="bottom",
            fontsize=7.4, fontweight="bold", color=arm_t[4] if idx_a > 0 else "#444",
        )

    ax_br.axhline(1.0, color=c_gray, ls=":", lw=1.0)
    ax_br.set_xticks(x_br)
    ax_br.set_xticklabels([a[0] for a in sp_arms], fontsize=8.0)
    ax_br.set_ylim(0, 4.55)
    ax_br.set_ylabel("End-to-End Speedup vs. Context Stuffing (600 W Solo)")
    ax_br.set_title("(B) Qwen4-35B-A3B End-to-End Speedup & Exact Match")
    ax_br.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(FIG_DIR / "readme_pipeline_and_proof.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig1_factorial_and_pareto()
    make_fig2_ablation_and_layers()
    make_fig3_systems_transfer()
    make_readme_figures()
    print(f"Generated 3 paper figures + 3 README figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
