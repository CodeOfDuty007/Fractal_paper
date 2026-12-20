# Scale Without Support

**Can a signal that separates human and machine writing across a corpus also classify a single short document?**

The groups separate in all 20 domain, generator and exponent comparisons in the paper. At the document level, adding fractal features leaves detector AUROC at **0.9984**. The experiments study how much of that gap comes from the length of text available to each estimator.

[Read the paper](paper/ICLR2027_ScaleWithoutSupport.pdf) · [Build the manuscript](paper/BUILD_NOTES.md) · [Inspect the experiments](experiments/README.md) · [Data provenance](data/DATA.md) · [Citation](CITATION.cff)

> This repository is anonymized for double-blind review. Please preserve anonymity in contributions and reports.

## Reading guide

| Question | Evidence |
| --- | --- |
| Do two parts of the same document agree? | [Split-half reliability](experiments/figures/t0_t1_reliability_by_construction.png) and [values by scorer](experiments/stats/t0_t1_MERGED_table.json) |
| How many tokens does a stable estimate require? | [Support curve](experiments/figures/t2_n_star_curve.png) and [thresholds](experiments/stats/t2_n_star_composition.json) |
| Do the features change detection at a fixed false-positive rate? | [Deployment metrics](experiments/stats/t8_deployment_metrics.json) |
| How can I repeat the analysis? | [Environment](#environment-setup), [pipeline](#reproducing-the-pipeline) and [code map](#code-map) |

## Overview

This study measures how token surprisal varies across scales. It compares the Hurst exponent **H** from rescaled-range analysis with the Hölder exponent **S** from return probabilities. A difference between populations and a repeatable measurement on one document are separate claims.

1. **Population.** Average across documents from a given domain and generator, then compare human and machine text.
2. **Document.** Split a document into parts, measure agreement and check what the features add to a detector.

The decomposition in Equation 2 separates the population term, the document-specific term and finite-sample estimation error. The support threshold `N*` is the length at which Spearman–Brown projected split-half reliability reaches 0.60.

## Key results

| Claim | Finding |
|---|---|
| Population-level separability | 20 of 20 (domain, generator, exponent) cells separate with non-overlapping 95% CIs; a second, differently biased estimator agrees on direction in 10 of 10 Hölder cells |
| Per-document utility | Adding all fractal features to an 85-feature detector leaves AUROC unchanged (0.9984) and TPR@1%FPR statistically unchanged (0.9587 → 0.9612); the family recovers only about a sixth of the achievable signal once the population is balanced by construction |
| Support requirement | `N*` — the support length at which split-half reliability crosses a preregistered 0.60 bar — is large enough that most real documents don't reach it; for the Hölder estimator (S) it is a **lower bound**, not a point estimate (the noise-floor calibration under-predicts real-text scatter by ~3.7–4.0×) |
| Robustness | Recall against same-lineage paraphrase (0.63–0.86) collapses to 1.2–4.5% under paraphrase from models outside the scorer's lineage, across a five-model capability ladder |
| Within-population signal | A weak but genuine document-level signal survives targeted confound checks (§4.2 in the paper): 0.198 vs. 0.125 chance, not population leakage |

[The manuscript](paper/ICLR2027_ScaleWithoutSupport.pdf) reports the confidence intervals and predictions. The [findings ledger](experiments/FINDINGS_LEDGER.md) records the checks behind each result.

## Repository structure

[Paper](paper/) · [Source](src/README.md) · [Statistics](experiments/stats/) · [Figures](experiments/figures/) · [Research log](findings/README.md)

<details>
<summary>Full directory layout</summary>

```
.
├── paper/                    # Full LaTeX source + compiled PDF (anonymized, ICLR2027 template)
│   ├── ICLR2027_ScaleWithoutSupport.tex
│   ├── ICLR2027_ScaleWithoutSupport.pdf
│   ├── references_090926.bib
│   ├── *.sty / *.bst / math_commands.tex  # ICLR2027 style files (flat, alongside main.tex)
│   ├── fig_*.tex              # Standalone TikZ figure sources
│   └── supplementary_figures/ # Figures used in the appendix
├── src/                      # Pipeline code, by stage (see Code map below)
│   ├── data_pipeline/         # Corpus acquisition + P0 -> P1 feature-store build
│   ├── features/               # Core fractal feature extraction + surprisal scoring
│   ├── diagnostics/            # Alignment probes, ablation-battery utilities
│   └── utils/                  # Tokenizer/environment sanity checks, plotting
├── experiments/               # T0-T10 statistical validation battery behind the paper's headline numbers
│   ├── code/                   # The 18 scripts that ran each test
│   ├── stats/                  # Computed statistics (JSON) — raw feature parquet excluded, see experiments/README.md
│   ├── figures/                 # The 10 generated figures
│   ├── logs/                    # Raw run logs
│   └── FINDINGS_LEDGER.md       # Consolidated dated outcome ledger
├── findings/                  # Dated research log: every verification / defect-fix pass, in order
├── results/                   # Standalone exploratory result figures not used in the final paper
├── data/                      # DATA.md: provenance + exact regeneration path (raw data not checked in)
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

</details>

### Code map

**`src/features/`** — the method itself

| Script | Role |
|---|---|
| `fractal_math.py` | Core multi-scale fractal feature extraction (H, S) from a token surprisal trajectory |
| `scorer.py` | Token-level surprisal scoring against a reference LM |

**`src/data_pipeline/`** — corpus acquisition + P0 -> P1 feature-store build

| Script | Role |
|---|---|
| `download_gagle_zip.py` / `hf_extractor.py` | Corpus acquisition |
| `build_p0_local.py` | Stage P0: corpus ingestion / local build |
| `build_p1_feature_store_cpu.py` / `build_p1_feature_store_gpu.py` | Stage P1: CPU and GPU (HPC, Family B) feature-store construction |
| `build_p1_join_feature_store.py` | Joins GPU shard outputs into one feature store |
| `reconcile_p1_against_p0.py` | Cross-checks P1 against P0 for coverage/drift |
| `backfill_gpu_shard_prefix.py` / `backfill_short_window_flag.py` | Post-hoc backfills applied to the feature store |
| `recompute_family_a_continuation_fix.py` | Recomputation after the Family A continuation-token fix |

**`src/diagnostics/`** — alignment probes + ablation-battery utilities

| Script | Role |
|---|---|
| `investigate_prompt_type_alignment.py` / `probe_cross_column_alignment.py` | Diagnostic probes into prompt-type / column alignment |
| `apply_per_row_cap.py` / `regress_candidate_cap.py` | Per-row capping and regression-candidate selection for the ablation battery |

**`src/utils/`** — environment and plotting

| Script | Role |
|---|---|
| `tokenizer_checkpoint_screen.py` / `mac_tokenizer_dryrun.py` / `fix_hf_symlinks.py` | Tokenizer/environment sanity utilities |
| `visualizer.py` | Result plotting |

The 18 scripts in `experiments/code/` (the T0–T10 validation battery) are documented
separately in [`experiments/README.md`](experiments/README.md).

## Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Final paper runs used Python 3.12.13, torch 2.13.0, transformers 5.14.1. GPU-heavy stages
(Family B) were run on an institutional HPC cluster; cluster-specific access/runbook details
aren't included here since they're internal to that infrastructure, not needed to reproduce
the analysis itself (which only depends on the requirements above).

## Reproducing the pipeline

The sequence below is a map of the research runs. Check the file paths, data prerequisites and local hardware settings in each script before running it. For the published statistics alone, start with [the stored results](experiments/stats/).

1. `python src/data_pipeline/download_gagle_zip.py` — fetch the GAGLE benchmark bundle.
2. `python src/data_pipeline/build_p0_local.py` — ingest and build the P0 corpus.
3. `python src/data_pipeline/build_p1_feature_store_cpu.py` (and, on a GPU/HPC node, `build_p1_feature_store_gpu.py` + `build_p1_join_feature_store.py`) — build the P1 multi-scale feature store.
4. `python src/data_pipeline/reconcile_p1_against_p0.py` — verify P1 coverage against P0.
5. `python src/features/fractal_math.py` — extract H and S fractal features.
6. Cross-check outputs against the corresponding dated report in `findings/`, which documents the expected shape and counts for that stage's output.
7. To reproduce the T0–T10 statistical validation battery (the numbers in the paper's
   results tables), run the scripts in `experiments/code/` against the resulting feature
   store — see [`experiments/README.md`](experiments/README.md).

See [`data/DATA.md`](data/DATA.md) for the full stage → script → output mapping and why raw
intermediate files (hundreds of MB to ~500MB each) aren't checked into this repo.

## Data availability

Raw and intermediate data files are not included — see [`data/DATA.md`](data/DATA.md) for
provenance, sizing, and the exact commands to regenerate them from the public GAGLE/RAID
source corpora.

## Statistical validation battery

[`experiments/`](experiments/) holds the actual T0–T10 test code, computed statistics,
and the 10 figures they generated — the artifacts directly behind the paper's headline
numbers (reliability construction, population-leakage controls, N* composition, RAID
cross-checks, matched-length sensitivity, deployment metrics). See
[`experiments/README.md`](experiments/README.md).

## Findings log

[`findings/`](findings/) is the project's dated research log — every methodological
verification, statistical check, and defect investigation, in the order it happened, so a
number in the paper can be traced back to the check that produced it. See
[`findings/README.md`](findings/README.md) for an index.

## Citation

```bibtex
@inproceedings{anonymous2027scalewithoutsupport,
  title     = {Scale Without Support: Multi-Scale Fractal Features for {LLM}-Generated-Text Detection},
  author    = {Anonymous},
  booktitle = {Submitted to the International Conference on Learning Representations (ICLR)},
  year      = {2027},
  note      = {Under double-blind review}
}
```

## License

Code is released under the [MIT License](LICENSE). See the paper PDF for the paper's own
copyright terms.
