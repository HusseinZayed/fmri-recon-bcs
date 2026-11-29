# Brain Contribution Score (BCS): worked demonstration on MindEye2

This repository contains the code for the worked demonstration of the baseline-specific **brain contribution score (BCS)** described in Section 10.3 of:

> *Generative Models for Reconstructing Viewed and Imagined Images from Functional MRI: A Systematic Review of Design Components* (manuscript under review).

The demonstration applies the score to a public, pretrained NSD reconstruction model (MindEye2, subject 1, 40 training sessions). It reports the paired difference Δc between brain-conditioned reconstructions and each prespecified null baseline, a label-permutation test of stimulus association, an oracle-conditioning reference and pathway contrasts. It does not train any model and uses no new participant data.

## What the pipeline computes

| Condition | Input to the SDXL-unCLIP generator | Role |
|---|---|---|
| `brain` | decoded conditioning latent, 3 repeats averaged | observed performance |
| `brain_1rep` | decoded latent from the first repeat only | repeat-averaging check |
| `label_permutation` | brain outputs scored against permuted target identities (no generation) | stimulus-association null |
| `null_uncond` | random-normal conditioning tokens (the unconditional input used for CFG) | prior-only baseline |
| `train_mean` | training-only mean decoded latent | prior-only baseline |
| `oracle` | OpenCLIP-bigG tokens of the target image | generator reference (not a null, not an fMRI ceiling) |
| `structural_only` / `semantic_only` / `full_system` | released MindEye2 outputs and the low-level pathway | pathway contrasts (full test set) |

All conditions share the same generator, sampler (EulerEDM, 38 steps, CFG 5.0), output size and seeds (noise seed 1000 + k). The image subset (N = 300 of the 1,000 NSD test images), seeds (K = 2), conditions, metrics and baselines are fixed in `analysis_plan.json` **before any image is generated**.

Metrics (higher is better): PixCorr, SSIM, AlexNet layers 2 and 5, Inception-v3, CLIP ViT-L/14, EfficientNet-B1 and SwAV, with the preprocessing of MindEye2's `final_evaluations.ipynb`. Feature metrics are per-pair Pearson correlations (EfficientNet-B1 and SwAV as r rather than the correlation distance 1 − r). The evaluated stage is the SDXL-unCLIP output before refinement, so absolute values differ from the published MindEye2 table.

Inference: image-level bootstrap with seeds averaged within image (B = 10,000), BCS_min recomputed inside every resample, and a within-subject label-association permutation test (B = 10,000). The permutation p-value applies only to the label-association test, not to the prior-only contrasts or to BCS_min.

## Notebooks and run order (Kaggle)

| Notebook | Kaggle settings | Inputs | Output |
|---|---|---|---|
| `nb1_decode.ipynb` | GPU T4 ×1, Internet on | none (downloads the public MindEye2 release from Hugging Face, `pscotti/mindeyev2`) | `bcs_stage1/`: decoded latents, low-level reconstructions, training-only mean latent, `analysis_plan.json` |
| `nb2_generate.ipynb` | GPU T4 ×2, Internet on | output of NB1 | `bcs_stage2/gen/`: generated images for every condition and seed (resumable across Kaggle runs) |
| `nb3_score.ipynb` | GPU T4 ×1, Internet on | outputs of NB1 and NB2 (one NB2 output only) | `bcs_results/`: `bcs_results.json`, `scores_<metric>.csv`, `score_matrices.npz`, `tab_bcs_demo.tex`, figures |

Run each notebook with **Save Version → Save & Run All (Commit)** and add its output as an input to the next one. A notebook imported into Kaggle starts with Accelerator = None; set the GPU before running. The helper modules (`bcs_core.py`, `bcs_metrics.py`, `bcs_analysis.py`) are written by NB3 itself; `paired_effects()` and `label_association_test()` reproduce the reference implementation released with the paper's Supplementary Data 1.

`extras/nb2b_fp32_check.ipynb` regenerates any missing or single-colour image with the UNet in fp32 and the same seed, and merges it with an earlier NB2 output. It was used to check deviation 1 below.

## Deviations from the analysis plan (disclosed)

1. **Null baseline, seed 1.** With seed 1, the null (random-token) conditioning produced a saturated single-colour image in both fp16 and fp32 sampling, for which PixCorr is undefined. The null baseline therefore uses seed 0 only (NB3 replaces the seed-1 null scores by the seed-0 scores, which is equivalent to using seed 0 alone). Because a blank image scores low on every metric, this makes the null baseline stronger and the reported Δnull conservative.
2. **Training-only mean latent.** The mean decoded latent was computed from the first 9,432 training trials of subject 1 (in session order) rather than all training trials; no test trials were used. `MAX_TRAIN_TRIALS = 9432` in NB1 reproduces this; set it to `None` to use all training trials.

Both deviations are also recorded in `bcs_results.json` under `"deviations"`.

## Requirements and third-party assets

The notebooks install their own dependencies on Kaggle and clone `MedARC-AI/MindEyeV2`. Model weights, the SDXL-unCLIP checkpoint, evaluation images and NSD-derived data are downloaded from their public sources and remain subject to their own licences and terms of use (including the NSD data terms). They are not redistributed here.

## Citation

If you use this code, please cite the paper above (citation details will be added on publication) and the MindEye2 paper (Scotti et al., ICML 2024).
