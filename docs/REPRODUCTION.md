# Reproduction Guide

This guide covers three workflows: (1) fast zero-GPU CPU verification (`< 15 s`, zero network access), (2) full GPU reproduction of both the frozen prefill study (Part A) and *Scry* Stages 0–3 (Part B), and (3) deterministic PDF release builds.

## 1. Environment Variables (Zero Hardcoded Paths)

All paths resolve through [`src/scry/config.py`](../src/scry/config.py). Every variable is optional:

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `SCRY_ARTIFACTS_DIR` | Location of bundled `artifacts/` | `<repo>/artifacts` |
| `SCRY_CKPT_DIR` | Local directory for trained BF16 / Mixed `W4/W8` checkpoints | `<repo>/checkpoints` |
| `SCRY_DATA_CACHE` | Cache directory for datasets, candidate pools, and BM25/BGE-M3 banks | `<repo>/.cache/scry` |
| `SCRY_MODEL_DIR` | Optional root containing local HuggingFace model snapshots | HuggingFace Hub IDs |
| `SCRY_MODEL_<TAG>` | Per-model local override (e.g. `SCRY_MODEL_QWEN35_4B=/path/to/model`) | HuggingFace Hub ID |
| `HF_HOME` | Standard HuggingFace cache directory | `~/.cache/huggingface` |
| `HF_HUB_OFFLINE` | Set to `1` to enforce strictly offline loading | Unset |

Legacy `RBW_*` environment variables (`RBW_MODEL_DIR`, `RBW_DATA_CACHE`, `RBW_ARTIFACTS_DIR`) continue to work for scripts under `scripts/frozen/`.

## 2. Zero-GPU CPU Audit & Tests (`< 15 s`, Offline)

```bash
pip install -e ".[dev]"
python3 reproduce.py --cpu
pytest -v
```

`reproduce.py --cpu` runs seven checks directly against bundled artifacts:
1. Verifies SHA-256 digests and byte sizes for every file in [`artifacts/SHA256SUMS.json`](../artifacts/SHA256SUMS.json), including all three frozen Wave-3 probe weights.
2. Verifies exact disjointness and SHA-256 hashes of `dev_1500` (`1,500`), `confirm_half1` (`2,642`), `reserve_half2` (`2,643`), and the permanently locked `SWE-bench_Verified \ SWE-bench_Lite` split (`407`, SHA-256 `29fa3bfa...`).
3. Runs live CPU PyTorch exactness proofs for both the Gate 0 GDN backward adjoint (`max_rel_err < 1e-5` FP32) and Scry's `O(L)` tail attention (`< 1e-5` forward and backward parity against dense $O(L^2)$ attention).
4. Recomputes frozen Wave-3 primary 5/5 paired 95% Tango CIs, F2 state-only retention, and B2 `d=20` vs. stuffing CIs from raw hit arrays in `artifacts/frozen_results/`.
5. Recomputes Scry Stage 0–3 SQuAD EM/F1 from raw `pred_ans` + `gold_answers.json.gz`, dynamic-`k` / Chain Recall / Passage F1 / Exact-Set EM from raw `scores` + `probs` + `gold_indices`, 2-param Platt ECE/AUROC from raw `p_sufficient`, full `N=1,000` 3-shuffle order-invariance flips and directional gaps from raw shuffle records, and paired 95% Tango CIs.
6. Verifies Mixed `W4/W8` Cholesky-GPTQ parity against BF16 on Stage 3 when present.
7. Scans every Python file across `src/`, `scripts/`, `tests/`, `paper/`, and `reproduce.py` for hardcoded local machine paths.

To regenerate all LaTeX tables and vector figures at the same time:

```bash
python3 reproduce.py --cpu --regen
```

## 3. End-to-End GPU Reproduction

Install GPU and fast-kernel extras on a CUDA workstation (reference hardware: NVIDIA RTX PRO 6000 Blackwell, 96 GB VRAM, PyTorch `2.15`, `transformers>=5.26`):

```bash
pip install -e ".[gpu,int4]"
# Optional fused Triton kernels for Qwen3.5 GDN layers:
pip install -e ".[fast-kernels]"
```

### Part A: Frozen Prefill Study (Scaling Laws, Wave 3, & Hybrid GDN Mechanics)

```bash
# Gate 0: GDN backward-adjoint numerical exactness on Qwen3.5-0.8B and 4B
python3 scripts/frozen/run_gate0_gdn_exactness.py --device cuda:0

# Wave 3: Sealed confirm_half1 (N=2,642) across three model families
python3 scripts/frozen/run_wave3_sealed_confirm.py --model_tag qwen35_4b --device cuda:0
python3 scripts/frozen/run_wave3_sealed_confirm.py --model_tag llama31_8b --device cuda:0
python3 scripts/frozen/run_wave3_sealed_confirm.py --model_tag mistral7b_v03 --device cuda:0

# Inspect all 40 Phase 2 and Phase 3 frozen experiments
python3 scripts/frozen/run_phase2_suite.py --list
python3 scripts/frozen/run_phase3_suite.py --list
```

### Part B: Scry Stages 0–3

```bash
# Stage 0: Build leak-free pools & 398.4K dev open-corpus indices, evaluate baselines
python3 scripts/stage0_build_indices.py
python3 scripts/stage0_eval_rerankers.py --device cuda:0
python3 scripts/stage0_eval_answerers.py --device cuda:0
python3 scripts/stage0_bench_latency.py --device cuda:0
python3 scripts/stage0_summarize.py

# Stage 1: Train 3-seed Scry-0.8B (query_prefix_repeat) & matched Pairwise-CE-0.8B
for SEED in 42 43 44; do
  python3 scripts/train_scry.py \
    --seed $SEED --order-mode query_prefix_repeat \
    --output-dir checkpoints/scry_0.8b_qrepeat_seed${SEED} --device cuda:0
  python3 scripts/train_pairwise_ce.py \
    --seed $SEED \
    --output-dir checkpoints/pairwise_ce_0.8b_seed${SEED} --device cuda:0
  python3 scripts/train_eval_stage1.py \
    --model-type scry \
    --checkpoint-dir checkpoints/scry_0.8b_qrepeat_seed${SEED}/final \
    --output-dir results/stage1/scry_0.8b_qrepeat_seed${SEED}/eval \
    --run-regime-a --run-order-invariance --run-sufficiency --run-regime-b-bm25 --run-regime-b-bge \
    --device cuda:0
  python3 scripts/train_eval_stage1.py \
    --model-type pairwise_ce \
    --checkpoint-dir checkpoints/pairwise_ce_0.8b_seed${SEED}/final \
    --output-dir results/stage1/pairwise_ce_0.8b_seed${SEED}/eval \
    --run-regime-a --run-regime-b-bm25 --run-regime-b-bge \
    --device cuda:0
done

# Stage 2: 5-answerer transfer (d=20, d=50, 398.4K), Scry-0.8B-Omni QA+Code, C2
python3 scripts/stage2_cross_answerer.py --device cuda:0
python3 scripts/train_stage2.py \
  --model-type scry --init-checkpoint checkpoints/scry_0.8b_qrepeat_seed42/final \
  --seed 42 --output-dir checkpoints/scry_0.8b_omni_seed42 --device cuda:0
python3 scripts/stage2_eval_code.py \
  --arms last2_bm25 bge_m3 jina_reranker_v3 pairwise_ce_0_8b scry_0_8b_bs1 scry_0_8b_bidir \
  --scry-ckpt checkpoints/scry_0.8b_omni_seed42/final --device cuda:0
python3 scripts/stage2_eval_c2.py \
  --arms frozen_qwen35_0_8b scry_0_8b_backbone_c2 scry_0_8b_w_weighted_c2 pairwise_ce_0_8b jina_reranker_v3 \
  --scry-ckpt checkpoints/scry_0.8b_omni_seed42/final --device cuda:0
python3 scripts/stage2_summarize.py

# Stage 3: Export Mixed W4/W8 Cholesky-GPTQ checkpoint (532.9 MiB resident) & sealed reserve_half2 (N=2,643)
python3 scripts/train_export_int4.py \
  --checkpoint-dir checkpoints/scry_0.8b_omni_seed42/final --quant-preset gptq_w4w8_gdn8 --device cuda:0
python3 scripts/stage3_build_indices.py --device cuda:0
python3 scripts/stage3_run_eval.py --task route --device cuda:0
python3 scripts/stage3_run_eval.py --task answer --answerer qwen35_4b --device cuda:0
python3 scripts/stage3_run_eval.py --task answer --answerer qwen35_9b --device cuda:0
python3 scripts/stage3_run_eval.py --task answer --answerer llama31_8b --device cuda:0
python3 scripts/stage3_run_eval.py --task order_suff --device cuda:0
python3 scripts/stage3_run_eval.py --task latency --device cuda:0
python3 scripts/stage3_summarize.py

# Or download the pinned v1.0.0 Stage-3 checkpoints directly from Hugging Face:
hf download repne/scry-0.8b-omni --revision f9e83366b2e33154bf59a3c8a3cd37bc7d77f5b9 --local-dir checkpoints/scry_0.8b_omni_bf16
hf download repne/scry-0.8b-omni-w4w8 --revision a59f133a95231720ebff85612749cb4fbaaab3ef --local-dir checkpoints/scry_0.8b_omni_int4
```

### Part B.1: Post-Stage-3 Dev Controls (`Decoded-SFT-0.8B`, Solo `bs=1 d=50` Latency, OOF `tau_f1`)

All post-Stage-3 control scripts run strictly on dev splits (never touching sealed `reserve_half2`):

```bash
# Matched fine-tuned autoregressive control (Seed 42, identical schedule_sha256)
python3 scripts/train_eval_decoded_sft.py --train --eval-dev --bench-latency --seed 42 --device cuda:0

# Matched single-query bs=1 vs bs=1 end-to-end d=50 latency across all five answerers
python3 scripts/stage2_bench_d50_bs1_e2e.py \
  --answerers qwen35_4b qwen35_9b llama31_8b mistral_7b --device cuda:0
python3 scripts/stage2_bench_d50_bs1_e2e.py \
  --answerers qwen4_35b_a3b --device-map auto

# Pure-CPU zero-2Wiki 5-fold OOF tau_f1 Passage F1 / Exact-Set EM analysis & summary report
python3 scripts/stage2_dev_f1_exact_set.py
python3 scripts/stage2_decoded_sft_report.py
```

## 4. Building the Paper PDF & Deterministic Release Assets

Compiled PDFs are excluded from Git via `.gitignore`. Build them locally or via GitHub Actions (`.github/workflows/ci-cpu.yml` and `.github/workflows/build-release-pdf.yml`):

```bash
cd paper
make tables          # Regenerate paper/tables/*.tex from artifacts/
make figures         # Regenerate paper/figures/*.{pdf,png} from artifacts/
make pdf             # Compile paper/main.pdf (requires latexmk/pdflatex or tectonic)
make release-assets VERSION=v1.0.0-preprint
```

`make release-assets` pins `SOURCE_DATE_EPOCH` from the tagged Git commit and omits variable PDF metadata dates/IDs, writing `release/scry-<VERSION>.pdf` and flat-basename `release/SHA256SUMS.txt` (covering the release PDF directly for `sha256sum -c SHA256SUMS.txt`, while `artifacts/SHA256SUMS.json`'s digest is printed separately in the release notes). When publishing on GitHub with Immutable Releases enabled, `.github/workflows/build-release-pdf.yml` generates a Sigstore/SLSA v1 build provenance attestation (`actions/attest@v4`) for both the release PDF and `SHA256SUMS.txt`, and creates a Draft release first so digests and provenance can be checked locally before publishing:

```bash
gh attestation verify scry-<VERSION>.pdf --repo <OWNER>/<REPO>
sha256sum -c SHA256SUMS.txt
```
