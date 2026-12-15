# Reproduction Guide

This guide covers three workflows: (1) fast offline CPU verification (~6 s, no GPU or network access), (2) full GPU reproduction of the Scry 2 multi-hop matrix and Scry 2.1 unified continuation experiments plus both one-shot holdout unseals, and (3) deterministic PDF builds.

## 1. Environment Variables

All paths resolve through [`src/scry/config.py`](../src/scry/config.py). Every variable is optional:

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `SCRY_ARTIFACTS_DIR` | Location of bundled `artifacts/` | `<repo>/artifacts` |
| `SCRY_CKPT_DIR` | Local directory for trained BF16 / Mixed W4/W8 checkpoints | `<repo>/checkpoints` |
| `SCRY_DATA_CACHE` | Cache directory for datasets, candidate pools, and BM25/BGE-M3 banks | `<repo>/.cache/scry` |
| `SCRY_MODEL_DIR` | Optional root containing local HuggingFace model snapshots | HuggingFace Hub IDs |
| `SCRY_MODEL_<TAG>` | Per-model local override (e.g. `SCRY_MODEL_QWEN35_4B=/path/to/model`) | HuggingFace Hub ID |
| `HF_HOME` | Standard HuggingFace cache directory | `~/.cache/huggingface` |
| `HF_HUB_OFFLINE` | Set to `1` to enforce strictly offline model/dataset loading | Unset |

## 2. Offline CPU Audit and Unit Tests (~6 s)

```bash
uv venv --python 3.12 --seed .venv
uv pip install --python .venv/bin/python -e ".[dev,int4]"
CUDA_VISIBLE_DEVICES="" .venv/bin/python reproduce.py --cpu
CUDA_VISIBLE_DEVICES="" .venv/bin/pytest -v
```

`reproduce.py --cpu` runs nine automated verification steps against `artifacts/`:
1. Checks SHA-256 digests and exact byte sizes for all 91 files in [`artifacts/SHA256SUMS.json`](../artifacts/SHA256SUMS.json).
2. Verifies mutual disjointness and SHA-256 digests across `musique_dev_tune` (1,208), `musique_dev_eval` (1,209), `2wiki_varcard_dev` (1,000), `sealed_v2_2wiki_varcard` (3,000), `v21_sealed_eval` (4,702), Scry's 2Wiki splits (1,500 / 2,642 / 2,643), and the shared repository's permanently sealed code-retrieval holdout (`SWE-bench_Verified \ Lite`, 407). It also validates [`PRE_UNSEAL_MANIFEST.json`](../artifacts/pre_unseal/PRE_UNSEAL_MANIFEST.json) (`1f01112a...`) and [`V21_PRE_UNSEAL_MANIFEST.json`](../artifacts/pre_unseal/V21_PRE_UNSEAL_MANIFEST.json) (`9fc1a421...`) against their archived unseal receipts and hashes all 39 v2 and 26 v2.1 bundled calibration JSONs (checkpoint weight digests are registered in the manifests for post-download verification).
3. Runs CPU PyTorch invariant checks for $O(L)$ FP32 sentinel tail attention (< 1e-5 forward and backward parity vs. dense $O(L^2)$ attention), contiguous 3-zone `M_bi` masking (0 padding `NaN`s, prefix/tail causality, bidirectional candidate zone), `LinkSetHead` 162-subset permutation equivariance + `CountHead` stop-gradient isolation, $U_{1/4}$ anti-hedging and non-mutating profile overrides, and float64 Clopper-Pearson lower confidence bounds.
4. Recomputes Scry 2 closed-pool d=20 and d=50 recall, Exact-Set EM, directional gaps, single-factor 0.8B ablations, and 10,000-draw paired 3-seed bootstrap confidence intervals (`seed=20261211`).
5. Recomputes open-corpus multi-anchor frontier metrics (BGE-M3 and BM25), audits the 122-file K=20 active pool-cap invariant, and recomputes `Qwen4-35B-A3B` and `Llama-3.1-8B-Instruct` SQuAD Exact Match directly from raw `pred_ans` strings and `gold_answers.json.gz`.
6. Recomputes all ten pre-registered Scry 2 confirmatory hypotheses (`H1..H10`, 10/10 PASS) and audits the 44-file K=20 active pool-cap invariant on `sealed_v2_2wiki_varcard` (N=3,000) directly from `artifacts/v2_results/sealed_varcard.json.gz`.
7. Verifies `Scry2-4B` Mixed W4/W8 (2.48 GiB VRAM, 3.17x VRAM / 3.26x disk compression, 0.166 pp max drop) parity, 600 W solo and end-to-end latencies, and 8-FullAttn-layer localization / 24L-28L truncation probes.
8. Recomputes Scry 2.1 dev `d=50` gains, `M0..M9` zero-training readout negative result, `Mixed-1h-4h-dev` Set-EM and `Qwen3.5-4B` Reader EM, `2Wiki-VarCard` `+18.63 pp` recovery vs. `MuSiQue` trade-off, 1-hop `d=20` slot bias, 600 W `d=100` (~30K+ token) long-pool latency scaling, and 12-metric Mixed W4/W8 parity (`4B` PASS <= 0.50 pp; `0.8B` 0.80 pp).
9. Recomputes all eight pre-registered Scry 2.1 confirmatory hypotheses (`H1..H8`: 7/8 PASS, `H2` FAIL) plus gold-document overlap-excluded sensitivity intervals on `v21_sealed_eval` (N=4,702) directly from `artifacts/v21_results/v21_sealed.json.gz`.

To regenerate all LaTeX tables (`paper/tables/*.tex`) and vector figures (`paper/figures/*.{pdf,png}`) from `artifacts/` at the same time:

```bash
.venv/bin/python reproduce.py --cpu --regen
```

## 3. End-to-End GPU Reproduction

Install GPU extras on a CUDA workstation (reference hardware: NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM, 600 W power cap):

```bash
.venv/bin/pip install -e ".[gpu,int4]"
# Optional fused Triton kernels for Qwen3.5 Gated DeltaNet layers:
.venv/bin/pip install -e ".[fast-kernels]"
```

### Step 1: Build Open-Corpus BM25 and Dense BGE-M3 Banks

```bash
.venv/bin/python scripts/build_open_corpus_banks.py --device cuda:0
```

### Step 2: Train the 3-Seed 2x2 Factorial Matrix ({Scry, Scry 2} x {0.8B, 4B}) or Download Pretrained Weights

Pretrained checkpoints can be downloaded directly from Hugging Face with pinned commit SHAs:

```bash
hf download repne/Scry2-0.8B       --revision 8a687a3bfb6e968403e7f9c0e37ef6f868cb9680 --local-dir checkpoints/scry_v2_0_8b_seed_42/final
hf download repne/Scry2-4B         --revision b7fe7a911e1e2fd8c6438941c2d679c15545b946 --local-dir checkpoints/scry_v2_4b_seed_42/final
hf download repne/Scry2-4B-W4W8    --revision fe484971ce9747d5d7bea207339bedf09e133bc4 --local-dir checkpoints/scry_v2_4b_w4w8_compact
hf download repne/Scry2.1-0.8B     --revision c7617a1bc64895c4df833466a657f5602b9f2378 --local-dir checkpoints/scry_v21_0_8b_seed_43/final
hf download repne/Scry2.1-0.8B-W4W8 --revision 030ac15f5fe169ffc144dbe399b403b9aceab57e --local-dir checkpoints/scry_v21_0_8b_w4w8
hf download repne/Scry2.1-4B       --revision a3996c9926753613485bbdaca06367c52fa211d8 --local-dir checkpoints/scry_v21_4b_seed_43/final
hf download repne/Scry2.1-4B-W4W8  --revision aeb64a3771c21f0875c6c2226ad1a72afc19c4e6 --local-dir checkpoints/scry_v21_4b_w4w8_compact
```

To train all four cells from scratch across three seeds, every checkpoint uses the constant-budget (N=23,938 pools, 2,993 optimizer steps) hop-rebalanced causal-prefix schedule and calibrates thresholds, temperatures, and cardinality biases on `musique_dev_tune` (N=1,208):

```bash
for SEED in 42 43 44; do
  # 0.8B original-schedule Scry baseline + 0.8B factorial pair
  .venv/bin/python scripts/train_scry_v2.py \
    --variant scry_v1_base_sched --model-id Qwen/Qwen3.5-0.8B --seed $SEED \
    --output-dir checkpoints/scry_v1_pub_0_8b_seed_${SEED} --device cuda:0

  .venv/bin/python scripts/train_scry_v2.py \
    --variant scry_v1 --model-id Qwen/Qwen3.5-0.8B --seed $SEED \
    --output-dir checkpoints/scry_v1_rebal_0_8b_seed_${SEED} --device cuda:0

  .venv/bin/python scripts/train_scry_v2.py \
    --variant scry_v2 --model-id Qwen/Qwen3.5-0.8B --seed $SEED \
    --output-dir checkpoints/scry_v2_0_8b_seed_${SEED} --device cuda:0

  # 4B factorial pair (selective GDN-MLP checkpointing enabled, ~41.5 GiB peak VRAM at d=20)
  .venv/bin/python scripts/train_scry_v2.py \
    --variant scry_v1 --model-id Qwen/Qwen3.5-4B --seed $SEED --selective-gdn-mlp-ckpt \
    --output-dir checkpoints/scry_v1_4b_seed_${SEED} --device cuda:0

  .venv/bin/python scripts/train_scry_v2.py \
    --variant scry_v2 --model-id Qwen/Qwen3.5-4B --seed $SEED --selective-gdn-mlp-ckpt \
    --output-dir checkpoints/scry_v2_4b_seed_${SEED} --device cuda:0
done

# Seed-42 FP32-master-weight control and single-factor 0.8B ablations (Section 5.1 & Appendix A):
.venv/bin/python scripts/train_scry_v2.py \
  --variant scry_v2 --model-id Qwen/Qwen3.5-0.8B --seed 42 --fp32-master-weights \
  --output-dir checkpoints/ablation_fp32_master_v2_0_8b_seed_42 --device cuda:0

for ABL in cand_bi_only set_head_only cand_bi_set_head_base_sched; do
  .venv/bin/python scripts/train_scry_v2.py \
    --variant $ABL --model-id Qwen/Qwen3.5-0.8B --seed 42 \
    --output-dir checkpoints/ablation_${ABL}_seed_42 --device cuda:0
done
```

### Step 3: Evaluate Closed-Pool (d=20, 50), Open-Corpus Frontier, External Rerankers, and Solo Latency

> **GPU Power-Cap Note:** Latency benchmarks (`--bench-latency`, `--bench-e2e-latency`, and `probe_4b_layers.py`) verify a `600 +/- 5 W` GPU power cap by default to match Tables 2, 6, and 7. On GPUs with a different power cap, pass `--allow-non-600w` to those commands.

```bash
# Evaluate all 15 multi-seed Scry / Scry 2 checkpoints (plus equal-latency Ensemble-0.8B control):
for SEED in 42 43 44; do
  .venv/bin/python scripts/eval_closed_and_open.py \
    --arm scry_v1_pub_08b --checkpoint-dir checkpoints/scry_v1_pub_0_8b_seed_${SEED}/final \
    --output-dir results/v2_closure/scry_v1_pub_08b_seed${SEED} --all-eval --bench-latency --device cuda:0

  .venv/bin/python scripts/eval_closed_and_open.py \
    --arm scry_v1_rebal_08b --checkpoint-dir checkpoints/scry_v1_rebal_0_8b_seed_${SEED}/final \
    --output-dir results/v2_closure/scry_v1_rebal_08b_seed${SEED} --all-eval --bench-latency --device cuda:0

  .venv/bin/python scripts/eval_closed_and_open.py \
    --arm scry_v2_08b --checkpoint-dir checkpoints/scry_v2_0_8b_seed_${SEED}/final \
    --output-dir results/v2_closure/scry_v2_08b_seed${SEED} --all-eval --bench-latency --device cuda:0

  .venv/bin/python scripts/eval_closed_and_open.py \
    --arm scry_v1_4b --checkpoint-dir checkpoints/scry_v1_4b_seed_${SEED}/final \
    --output-dir results/v2_closure/scry_v1_4b_seed${SEED} --all-eval --bench-latency --device cuda:0

  .venv/bin/python scripts/eval_closed_and_open.py \
    --arm scry_v2_4b --checkpoint-dir checkpoints/scry_v2_4b_seed_${SEED}/final \
    --output-dir results/v2_closure/scry_v2_4b_seed${SEED} --all-eval --bench-latency --device cuda:0
done

.venv/bin/python scripts/eval_closed_and_open.py \
  --arm ensemble_08b --checkpoint-dir checkpoints/scry_v2_0_8b_seed_42/final \
  --output-dir results/v2_closure/ensemble_08b_seed42 --all-eval --bench-latency --device cuda:0

# Evaluate Seed-42 FP32-master control and single-factor 0.8B ablations (builds inputs for ablation_08b.json.gz):
.venv/bin/python scripts/eval_closed_and_open.py \
  --arm ablation_fp32_master_v2_08b \
  --checkpoint-dir checkpoints/ablation_fp32_master_v2_0_8b_seed_42/final \
  --output-dir results/v2_closure/ablation_fp32_master_v2_08b_seed42 \
  --all-closed --device cuda:0

for ABL in cand_bi_only set_head_only cand_bi_set_head_base_sched; do
  .venv/bin/python scripts/eval_closed_and_open.py \
    --arm $ABL --checkpoint-dir checkpoints/ablation_${ABL}_seed_42/final \
    --output-dir results/v2_closure/${ABL}_seed42 \
    --eval-msq-tune --eval-varcard --device cuda:0
done
.venv/bin/python scripts/eval_closed_and_open.py \
  --arm scry_v2_08b --checkpoint-dir checkpoints/scry_v2_0_8b_seed_42/final \
  --output-dir results/v2_closure/scry_v2_08b_seed42 \
  --eval-msq-tune --device cuda:0

# External reranker baselines run directly from their Hugging Face IDs without --checkpoint-dir:
for EXT in qrranker_4b jina_v3_5 jina_v3 qwen3_reranker_4b bge_v2_m3 blockrank_7b reasonrank_7b; do
  .venv/bin/python scripts/eval_closed_and_open.py \
    --arm $EXT --output-dir results/v2_closure/${EXT} --all-eval --bench-latency --device cuda:0
done

# Pool-transfer diagnostic (jina-reranker-v3.5 scored on Scry2-4B's Turn-2/3 pools) & Qwen3.5-4B VarCard bounds:
.venv/bin/python scripts/eval_closed_and_open.py \
  --arm jina_v3_5_scry4b_qtransfer --scry4b-oc-dir results/v2_closure/scry_v2_4b_seed42 \
  --output-dir results/v2_closure/jina_v3_5_scry4b_qtransfer --all-open-corpus --device cuda:0

.venv/bin/python scripts/eval_closed_and_open.py \
  --eval-varcard-4b-bounds --bounds-out-path results/v2_closure/varcard_4b_reader_bounds.json --device cuda:0
```

### Step 4: Downstream Frozen Reader Routing, 4B Layer Probes, and 2.48 GiB Mixed W4/W8 Export

```bash
# Frozen Qwen4-35B-A3B MoE (batched EM at d=50 + idle 600 W solo bs=1 E2E latency on stratified N=200 at d=50, 100)
.venv/bin/python scripts/eval_qwen35b_routing.py --device cuda:0
.venv/bin/python scripts/eval_qwen35b_routing.py --bench-e2e-latency --device cuda:0
.venv/bin/python scripts/eval_llama_transfer.py --device cuda:0

# 8-FullAttn-layer bridge localization, LinkSetHead knock-out, & 24L/28L zero-retraining truncation
.venv/bin/python scripts/probe_4b_layers.py --eval-truncated-heldout --device cuda:0

# Export 2.48 GiB Cholesky-GPTQ Mixed W4/W8 4B checkpoint (g=128) and verify <= 0.50 pp BF16 parity
.venv/bin/python scripts/export_quant_w4w8.py \
  --checkpoint-dir checkpoints/scry_v2_4b_seed_42/final \
  --output-dir checkpoints/scry_v2_4b_w4w8_compact \
  --quant-preset gptq_w4w8_compact --group-size 128 --embed-group-size 128 \
  --bench-latency --device cuda:0
```

### Step 5: Pre-Unseal Verification, One-Shot Sealed Evaluation (N=3,000), and Result Bundling

`scripts/run_sealed_unseal.py` supports four separated modes:
1. `--create-manifest` (0 sealed hits): hashes freshly trained checkpoints under `checkpoints/`, tune calibration JSONs under `results/v2_closure/`, and the packaged runner files into a freshly locked `PRE_UNSEAL_MANIFEST.json` preserving the 10 pre-registered hypotheses (`H1..H10`).
2. `--dry-run-dev` (0 sealed hits): verifies the manifest and runs the aggregation and 10,000-draw bootstrap CI pipeline on `2wiki_varcard_dev` outputs in `--closure-dir` (optionally asserting 1e-6 parity against `--reference-summary`).
3. `--rehearse-dev` (0 sealed hits): runs live end-to-end GPU inference rehearsal on `2wiki_varcard_dev[:32]`.
4. `--live-unseal --confirm-unseal-sealed-varcard`: checks for a clean Git working tree, verifies 64-character SHA-256 digests of all 17 checkpoints and calibration JSONs against `--manifest`, writes `results/v2_unseal/v2_unseal_receipt.json` (using repo-relative paths), and evaluates `sealed_v2_2wiki_varcard` (N=3,000) once.

```bash
# Lock freshly retrained checkpoints before unsealing (omit --create-manifest if replaying the original 17 checkpoints):
.venv/bin/python scripts/run_sealed_unseal.py \
  --create-manifest --ckpt-dir checkpoints --closure-dir results/v2_closure \
  --out-manifest results/v2_closure/PRE_UNSEAL_MANIFEST.json

.venv/bin/python scripts/run_sealed_unseal.py \
  --dry-run-dev --manifest results/v2_closure/PRE_UNSEAL_MANIFEST.json

.venv/bin/python scripts/run_sealed_unseal.py \
  --live-unseal --confirm-unseal-sealed-varcard \
  --manifest results/v2_closure/PRE_UNSEAL_MANIFEST.json --devices cuda:0,cuda:1

# Pack raw results/ JSONs into columnar artifacts_repro/v2_results/*.json.gz bundles (preserving tracked artifacts/):
.venv/bin/python scripts/pack_results_bundle.py \
  --closure-dir results/v2_closure --unseal-dir results/v2_unseal \
  --artifacts-dir artifacts_repro --copy-calibration --update-sha256

# Audit the freshly packed Scry 2 reproduction bundle and seal receipt offline:
SCRY_ARTIFACTS_DIR=artifacts_repro .venv/bin/python reproduce.py --cpu --v2-only
```

### Step 6: Scry 2.1 Unified 1-4-Hop Continuation, Pre-Unseal Lock, and Sealed Holdout (N=4,702)

```bash
# 1. Download public benchmarks and build non-sealed dev/cal pools + hard-rank continuation banks (0 sealed reads):
.venv/bin/python scripts/build_v21_banks_and_pools.py --all --device cuda:0

# 2. Zero-training readout adapter negative-result ablation (M0..M9) on frozen Scry 2:
.venv/bin/python scripts/eval_v21_zero_train_ablation.py \
  --ckpt-dir checkpoints/scry_v2_4b_seed_42/final \
  --pools-dir .cache/scry/v21_eval_pools \
  --out-json results/v21_phase1/zero_train_m0_m9_4b.json --device cuda:0

# 3. Progressive 1-4-hop continuation from the Scry 2 checkpoints (locked r*=0.30, S*_08b=800, S*_4b=1200):
for SEED in 42 43 44; do
  .venv/bin/python scripts/train_scry_v21.py \
    --start-ckpt checkpoints/scry_v2_0_8b_seed_${SEED}/final \
    --onehop-bank .cache/scry/v21_stage1_1hop_bank.json \
    --multihop-bank .cache/scry/v21_stage1_multihop_bank.json \
    --eval-pools-dir .cache/scry/v21_eval_pools \
    --out-dir checkpoints/scry_v21_08b_seed${SEED} \
    --seed $SEED --ratio-1hop 0.30 --steps 800 --lr-head 2e-4 --lr-scale 1.0 --device cuda:0

  .venv/bin/python scripts/train_scry_v21.py \
    --start-ckpt checkpoints/scry_v2_4b_seed_${SEED}/final \
    --onehop-bank .cache/scry/v21_stage1_1hop_bank.json \
    --multihop-bank .cache/scry/v21_stage1_multihop_bank.json \
    --eval-pools-dir .cache/scry/v21_eval_pools \
    --out-dir checkpoints/scry_v21_4b_seed${SEED} \
    --seed $SEED --ratio-1hop 0.30 --steps 1200 --lr-head 1.2e-4 --lr-scale 0.5 --device cuda:0
done

# 4. Fit joint 3-seed Scry + external calibrations on v21_cal_fit / v21_cal_val and lock a fresh V21_PRE_UNSEAL_MANIFEST.json (0 sealed hits):
.venv/bin/python scripts/run_v21_sealed_unseal.py \
  --calibrate-arms --ckpt-dir checkpoints \
  --eval-pools-dir .cache/scry/v21_eval_pools \
  --v2-closure-dir results/v2_closure \
  --cal-out-dir results/v21_closure/calibration --device cuda:0

.venv/bin/python scripts/run_v21_sealed_unseal.py \
  --create-manifest --ckpt-dir checkpoints \
  --cal-out-dir results/v21_closure/calibration \
  --v2-closure-dir results/v2_closure \
  --out-manifest results/v21_closure/V21_PRE_UNSEAL_MANIFEST.json

# Verify the v2.1 pre-unseal lock and all 15 checkpoint digests on disk before unsealing:
.venv/bin/python scripts/run_v21_sealed_unseal.py \
  --verify-only --verify-checkpoints --ckpt-dir checkpoints \
  --manifest results/v21_closure/V21_PRE_UNSEAL_MANIFEST.json

# 5. Export Mixed W4/W8 quantized Scry 2.1 checkpoints (50/50 1-hop + MuSiQue GPTQ) and check 12-metric parity:
.venv/bin/python scripts/export_v21_quant_w4w8.py \
  --ckpt-dir checkpoints/scry_v21_4b_seed43/final \
  --cal-profiles results/v21_closure/calibration/scry_v21_4b_seed43/calibration_profiles_3seed.json \
  --onehop-bank .cache/scry/v21_stage1_1hop_bank.json \
  --eval-pools-dir .cache/scry/v21_eval_pools \
  --out-dir checkpoints/scry_v21_4b_w4w8_compact \
  --quant-preset gptq_w4w8_compact --group-size 128 --embed-group-size 128 --device cuda:0

.venv/bin/python scripts/export_v21_quant_w4w8.py \
  --ckpt-dir checkpoints/scry_v21_08b_seed43/final \
  --cal-profiles results/v21_closure/calibration/scry_v21_08b_seed43/calibration_profiles_3seed.json \
  --onehop-bank .cache/scry/v21_stage1_1hop_bank.json \
  --eval-pools-dir .cache/scry/v21_eval_pools \
  --out-dir checkpoints/scry_v21_08b_w4w8 \
  --quant-preset gptq_w4w8 --group-size 32 --embed-group-size 64 --device cuda:0

# 6. One-shot sealed holdout evaluation (v21_sealed_eval, N=4,702, H1..H8) and bundle packing:
.venv/bin/python scripts/run_v21_sealed_unseal.py \
  --live-unseal --confirm-unseal-v21-sealed --ckpt-dir checkpoints \
  --manifest results/v21_closure/V21_PRE_UNSEAL_MANIFEST.json \
  --out-dir results/v21_unseal --device cuda:0

.venv/bin/python scripts/pack_v21_results_bundle.py \
  --src-root . --unseal-dir results/v21_unseal \
  --manifest results/v21_closure/V21_PRE_UNSEAL_MANIFEST.json \
  --artifacts-dir artifacts_repro --copy-calibration --update-sha256sums

# 7. Audit both Scry 2 and Scry 2.1 reproduced bundles and seal receipts end to end:
SCRY_ARTIFACTS_DIR=artifacts_repro .venv/bin/python reproduce.py --cpu
```

## 4. Building the Paper PDF and Deterministic Release Assets

```bash
cd paper
make tables          # Regenerate paper/tables/*.tex from bundled artifacts/
make figures         # Regenerate paper/figures/*.{pdf,png} from bundled artifacts/
make pdf             # Compile paper/main.pdf (requires latexmk, pdflatex+bibtex, or tectonic)
make release-assets VERSION=v1.2.0

# Or regenerate tables, figures, and PDF from a freshly packed reproduction bundle:
make pdf ARTIFACTS_DIR=../artifacts_repro
```
