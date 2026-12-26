<div align="center">

# NexViTAD

**Few-shot Unsupervised Cross-Domain Defect Detection<br>via Vision Foundation Models and Multi-Task Learning**

[![arXiv](https://img.shields.io/badge/preprint-arXiv%3A2507.07579-b31b1b.svg)](https://arxiv.org/abs/2507.07579)
[![License: MIT](https://img.shields.io/badge/license-MIT-yellow.svg)](License)
[![Python](https://img.shields.io/badge/Python-3.9%2B-3776ab.svg)](requirements.txt)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0-ee4c2c.svg)](https://pytorch.org/)

Tianwei Mu · Feiyu Duan · Bo Zhou · Mingzhe Yuan · Wenhong Wang · Dan Xue

*Code of the NexViTAD preprint, and of the re-evaluation that asks what its trained parts contribute.*

[Overview](#overview) · [Results](#results) · [Re-evaluation](#re-evaluation-what-the-trained-parts-contribute) · [Installation](#installation) · [Data](#data-preparation) · [Usage](#usage) · [Citation](#citation)

</div>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of NexViTAD">
</p>
<p align="center"><b>Figure 1.</b> NexViTAD. (a) Training: hierarchical adapters in a frozen Hiera-H, fused with frozen DINOv2 features, and multi-task decoders with a pseudo-labelling head for the unlabelled target. (b) Inference: a memory bank of normal target images, Sinkhorn K-means prototypes and distance maps. Figure from the preprint.</p>

## TL;DR

**NexViTAD** detects defects on a product for which no defect image exists: the encoders are adapted on the labelled defects of other products (adapters, projections, multi-task decoders, pseudo-labels on the target), and at inference the trained decoders are dropped in favour of a memory bank of a few normal images of the target. This repository contains

1. the **training and inference code** of the preprint ([arXiv:2507.07579](https://arxiv.org/abs/2507.07579)), with the folder paths taken from the environment and the command line;
2. the **re-evaluation** of the same checkpoints under the standard few-shot cross-domain protocol, against the same encoders *without any training*, and a study of both on production data (`evaluation/`), with every result file.

The short version of the re-evaluation: under the standard protocol, the trained parts of NexViTAD change image-level AUROC by **at most 1.8 points, never upwards**; frozen DINOv2 features scored by nearest neighbours reach **96.2** (MVTec-AD) and **84.5** (VisA) AUROC against **95.2** and **82.1** for the adapted features. What limits such a detector on a production line is the normal reference library it is scored against, not the adaptation of the features. Details and numbers below.

## News

- **2026-12** — code released; re-evaluation and production-data study added (`evaluation/`).
- **2025-07** — preprint posted ([arXiv:2507.07579](https://arxiv.org/abs/2507.07579)).

## Overview

A production line rarely has labelled defects for a new product, but it usually has normal images. Few-shot cross-domain defect detection uses both facts: a model learns from the labelled defects of *source* products and is applied to a *target* product of which only a handful of normal images are known.

NexViTAD builds such a detector on two frozen vision foundation models and adapts them with a small number of trained parts:

- **Hiera-H** (hierarchical ViT, huge, 224 px) provides four feature levels (56, 28, 14 and 7 px, with 256–2048 channels). A **hierarchical adapter** (down-projection to a bottleneck of 64, GELU, up-projection, skip connection) is inserted after every stage.
- **DINOv2 ViT-S/14** provides semantic patch tokens (384 channels) of the same image, slightly blurred. A **projection** (1 × 1 convolutions) aligns them with the Hiera channels of every level, and they are **interleaved** with the adapted Hiera features.
- **Multi-task decoders**: one hierarchical (U-Net type) decoder per source category segments the defects of that category, trained with cross-entropy on the source masks (Adam, 50 epochs, batch size 1).
- **Pseudo-labelling head**: for the unlabelled target images, a light head predicts pixel labels above a confidence of 0.7, and a consistency loss on augmented copies trains the target head with them.
- **Inference without the decoders**: the adapted encoder features of *M* = 10 normal target images form a memory bank; Sinkhorn K-means compresses it into *K* = 30 prototypes per level; a test patch is scored by its distance to the nearest prototype; maps are upsampled, Gaussian-filtered and fused over the four levels (average, weighted, maximum or voting).

<p align="center">
  <img src="assets/architecture.png" width="88%" alt="Architecture of NexViTAD">
</p>
<p align="center"><b>Figure 2.</b> Encoder–decoder of NexViTAD: Hiera adapter, DINOv2 projection and interleaving, multi-task decoder with source-domain and target-domain heads. Figure from the preprint.</p>

## Results

### As reported in the preprint

Target-domain performance on MVTec-AD for the source/target splits of the paper (preprint, Table 1; per cent):

| Source / target categories | AUC | AP | PRO |
|:--:|:--:|:--:|:--:|
| 11 / 1 | 97.53 | 70.36 | 95.17 |
| 10 / 2 | 97.19 | 65.54 | 95.00 |
| 9 / 3 | 95.96 | 60.72 | 96.36 |
| 8 / 4 | 95.93 | 52.65 | 99.09 |

Comparison with cross-domain detectors, 11 sources / 1 target (preprint, Table 2; per cent):

| Method | AUC | AP | PRO |
|:--|:--:|:--:|:--:|
| CAI-N | 95.6 | 62.6 | 87.5 |
| CAI-M | 94.7 | 61.6 | 86.6 |
| XDNet | 96.6 | 65.1 | 92.4 |
| **NexViTAD** | **97.5** | **70.4** | **95.2** |

These numbers follow the protocol of the preprint: the best of 20 random splits per configuration, pixel-level AUC / AP computed per image on the defect images of the target (normal images excluded, maps normalised per image), produced by `evaluate_all_models.py`. They are not comparable with the standard protocol of the field; the next section re-scores the same checkpoints.

<p align="center">
  <img src="assets/qualitative.png" width="80%" alt="Qualitative defect detection results on MVTec-AD">
</p>
<p align="center"><b>Figure 3.</b> Qualitative results on the MVTec-AD target domains (11 / 1 split): image, ground truth and anomaly map. Figure from the preprint. MVTec-AD images © MVTec Software GmbH, CC BY-NC-SA 4.0.</p>

### Re-evaluation: what the trained parts contribute

Every feature source is scored by **one** implementation of the memory-bank inference, under the standard few-shot cross-domain protocol: official train/test split, a memory bank of *K* = 10 normal train images of the held-out target, five seeded draws, every official test image (normal images included); means ± standard deviation over the twelve targets and five draws.

**MVTec-AD**, 11 source categories / 1 target (per cent):

| Features | Trained parts | Scoring | Image AUROC | Pixel AUROC | AUPRO |
|:--|:--|:--|:--:|:--:|:--:|
| NexViTAD, single decoder | adapters, projection, decoder | nearest neighbour | 95.2 ± 0.6 | 97.6 ± 0.1 | 89.2 ± 0.5 |
| NexViTAD, multi-task + pseudo-labels | adapters, projection, decoders | nearest neighbour | 95.1 ± 0.6 | 97.6 ± 0.1 | 88.7 ± 0.7 |
| Hiera-H + DINOv2 | none (frozen) | nearest neighbour | 95.5 ± 0.7 | 97.7 ± 0.1 | 88.9 ± 0.5 |
| Hiera-H | none (frozen) | nearest neighbour | 92.4 ± 0.4 | 96.4 ± 0.1 | 86.6 ± 0.7 |
| DINOv2 ViT-S/14 | none (frozen) | nearest neighbour | **96.2 ± 0.3** | 96.8 ± 0.1 | 88.1 ± 0.4 |
| DINOv2 ViT-S/14, 448 px | none (frozen) | nearest neighbour | **98.0 ± 0.3** | **97.3 ± 0.1** | **91.1 ± 0.1** |
| DINOv2 tokens, linear read-out | logistic regression on the source defects | pixel-wise | 84.1 | 84.4 | 68.2 |
| DINOv2 tokens, linear read-out | as above, plus the 10 normal target images | pixel-wise | 89.9 | 88.6 | 73.9 |

**VisA**, 11 source objects / 1 target (per cent):

| Features | Trained parts | Scoring | Image AUROC | Pixel AUROC | AUPRO |
|:--|:--|:--|:--:|:--:|:--:|
| NexViTAD, multi-task decoders | adapters, projection, decoders | nearest neighbour | 82.1 ± 0.6 | **97.5 ± 0.1** | 78.1 ± 1.2 |
| Hiera-H + DINOv2 | none (frozen) | nearest neighbour | 83.1 ± 0.9 | 97.2 ± 0.1 | 75.6 ± 0.6 |
| Hiera-H | none (frozen) | nearest neighbour | 79.8 ± 0.6 | 97.2 ± 0.1 | 79.1 ± 0.6 |
| DINOv2 ViT-S/14 | none (frozen) | nearest neighbour | 84.5 ± 1.0 | 93.0 ± 0.1 | 66.7 ± 0.4 |
| DINOv2 ViT-S/14, 448 px | none (frozen) | nearest neighbour | **86.0 ± 0.6** | 96.9 ± 0.1 | **82.6 ± 0.7** |
| DINOv2 tokens, linear read-out | logistic regression on the source defects | pixel-wise | 75.9 | 90.6 | 70.1 |
| DINOv2 tokens, linear read-out | as above, plus the 10 normal target images | pixel-wise | 82.7 | 91.6 | 72.3 |

<p align="center">
  <img src="assets/reevaluation.png" width="100%" alt="Adapted against frozen features under the standard protocol">
</p>
<p align="center"><b>Figure 4.</b> Adapted against frozen features under the standard protocol (means of the tables above). A higher input resolution of the frozen model buys more than any trained part.</p>

What the re-evaluation finds:

1. **Adapting the features does not help.** Adapters, decoders and pseudo-labels change image-level AUROC by at most 1.8 points across every configuration and never upwards (MVTec-AD: 95.2 against 95.5 for the same encoders without training). Their largest effect is on localisation (AUPRO, up to 2.7 points, in either direction). The Sinkhorn K-means prototypes of the preprint behave like the patch memory and are reported alongside it.
2. **Frozen DINOv2 features with nearest-neighbour scoring are the stronger baseline**: 96.2 / 84.5 AUROC at 224 px and 98.0 / 86.0 at 448 px input, with the best AUPRO on both benchmarks at 448 px.
3. **A read-out trained on the source defects is not a substitute for the memory of the target.** It stays 8.6 to 12.1 points behind a memory of ten normal target images; given those images as well, it remains behind on MVTec-AD and draws level on VisA.

### On production data

The study continues on **19,749 defect crops in seven classes and 16,231 normal crops** of flexible printed circuit boards, collected over fourteen months on the lines of AKM Meadville. Because normal and defect crops of such data are separable at 0.995 AUROC *without* the defect, a **paired-window protocol** compares every defect window with a defect-free window of the *same* crop, with a placebo window as control. With frozen DINOv2 features:

- the adapted features of NexViTAD change image-level AUROC by **at most 0.4 points** on these crops (73.8 for a single-decoder checkpoint, 73.7 with multi-task decoders and pseudo-labels, 73.4 for the same encoders frozen, 73.9 for DINOv2 alone);
- the **source of the reference library** moves the same metric between **51.7** (200 normal MVTec-AD images) and **80.2** (defect-free windows of the same class);
- defect tokens kept in the library cost **12.9** points, and a library that is not refreshed loses **11.3** points within five months;
- DINOv2 at 448 px instead of 224 px gains about five points (78.8 against 73.9).

The production crops are **not public**; they are available on request with the permission of the company.

## Installation

```bash
git clone https://github.com/mutianwei521/NexViTAD.git
cd NexViTAD
conda create -n nexvitad python=3.9 -y && conda activate nexvitad
pip install torch==2.0.0 torchvision==0.15.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

Tested with Python 3.9.21, PyTorch 2.0.0 (CUDA 11.8), `hiera-transformer` 0.1.4. Inference and the re-evaluation run on one 8 GB GPU; the training of the preprint used an A100 (40 GB).

### Encoder weights

Both encoders are frozen and are pulled by `torch.hub` at the first call:

| Encoder | Weights | Loaded by |
|:--|:--|:--|
| Hiera-H, 224 px (MAE pre-training, ImageNet-1k fine-tuning) | `hiera_huge_224.pth`, 8.1 GB | `hiera.hiera_huge_224(pretrained=True)` |
| DINOv2 ViT-S/14 | `dinov2_vits14_pretrain.pth`, 88 MB | `dinov2Projection.load_dinov2_vits14()` |

They are cached under `TORCH_HUB_DIR` (set it to choose the folder) or under torch's default `~/.cache/torch/hub`, as `checkpoints/<file>` and, for the model code of DINOv2, as `facebookresearch_dinov2_main/`.

> **Python 3.9:** the current `main` branch of the DINOv2 repository needs Python 3.10 (`float | None` annotations). Clone the commit that every number of `evaluation/` was run with into the torch.hub folder beforehand; the code picks it up from there:
>
> ```bash
> export TORCH_HUB_DIR=/path/to/torch_hub && mkdir -p "$TORCH_HUB_DIR"
> git clone https://github.com/facebookresearch/dinov2 "$TORCH_HUB_DIR/facebookresearch_dinov2_main"
> git -C "$TORCH_HUB_DIR/facebookresearch_dinov2_main" checkout 4d83ffd
> ```
>
> For an offline machine, place the two weight files in `$TORCH_HUB_DIR/checkpoints/` yourself.

## Data preparation

`prepare_data.py` arranges the official releases into the folder layout the scripts expect (copies; `--link` makes hard links on one drive). The file names are kept, so the official splits stay visible.

```bash
python prepare_data.py mvtec /path/to/mvtec_anomaly_detection      # MVTec-AD  -> dataset/
python prepare_data.py visa  /path/to/VisA                        # VisA      -> dataset/Train/VisA, dataset/Test/VisA
```

```
dataset/
├── Train/mvtec_anomaly_detection/<category>/            12 source categories (bottle … wood)
│   ├── images/<category>-test-<defect>-<id>.png         labelled defects (the official test images)
│   └── ground_truth/<defect>/<id>_mask.png
├── Test/mvtec_anomaly_detection/<category>/images/      15 categories, every normal image
│   ├── <category>-train-good-<id>.png
│   └── <category>-test-good-<id>.png
├── Train/VisA/<object>/Data/Images/Anomaly, Data/Masks/Anomaly, image_anno.csv
└── Test/VisA/<object>/Data/Images/Anomaly, Data/Images/Normal, Data/Masks/Anomaly
```

- **MVTec-AD** (12 object and texture categories used as sources; all 15 categories provide normal target images): [MVTec Software GmbH](https://www.mvtec.com/company/research/datasets/mvtec-ad), licence CC BY-NC-SA 4.0.
- **VisA** (12 objects): [amazon-science/spot-diff](https://github.com/amazon-science/spot-diff), licence CC BY 4.0.
- The re-evaluation of `evaluation/` reads the **official** VisA release with its `split_csv/1cls.csv` (`VISA_DIR`, default `dataset/VisA_20220922`).

The VisA folders of the training scripts are taken from `VISA_TRAIN_DIR` and `VISA_TEST_DIR` (defaults `dataset/Train/VisA`, `dataset/Test/VisA`).

## Usage

All commands are run from the root of the repository.

### Training

| Command | Trains | Writes |
|:--|:--|:--|
| `python train_semi_supervised.py` | 11 sources / 1 target with multi-task decoders and the pseudo-labelling head; every one of the 12 categories is held out once | one run per held-out category |
| `python train_mvtec_combinations.py` | 8–11 source categories, 20 random combinations per size (the 11/1 … 8/4 splits), multi-task decoders | `outputs_traverse2/mvtec_combinations/` |
| `python train_mvtec_combinations_single_decoder.py` | the same with one shared decoder | `outputs_traverse2_single_decoder/mvtec_combinations/` |
| `python train_semi_supervisedmulti.py` | 8–10 source categories and several unlabelled targets, 20 random draws per size | `outputs_traverse3/semi_supervised/` |
| `python train_Visa_combinations.py` | the combinations on the VisA objects | as above |

A run stores `final_model.pth` (adapters, DINOv2 projection, decoder(s), source categories) together with its summary files; each run takes several hours on one GPU.

### Memory-bank inference on trained checkpoints

```bash
python evaluate_all_models.py outputs_traverse1/training_X outputs/model_evaluations           # multi-task checkpoints
python evaluate_all_models_decoder.py outputs_traverse2_single_decoder/mvtec_combinations outputs/model_evaluations_decoder
python evaluateVisa_all_models.py <folder with VisA runs> outputs/model_evaluations_visa
python visualize_clusters.py  outputs_traverse2_single_decoder/mvtec_combinations outputs/cluster_visualizations    # prototypes and their U-Map embedding
python visualize_clusters2.py outputs_traverse2_single_decoder/mvtec_combinations outputs/cluster_visualizations2
```

These scripts compute the metrics of the preprint on every category a checkpoint was not trained on (and on its source categories), with the four fusion methods.

### Inference on one target category

```bash
python crossDomainTest4_inference.py \
    --checkpoint outputs_traverse2_single_decoder/mvtec_combinations/combination_4_size_11/final_model.pth \
    --test_images   dataset/Train/mvtec_anomaly_detection/bottle/images \
    --test_masks    dataset/Train/mvtec_anomaly_detection/bottle/ground_truth \
    --memory_images dataset/Test/mvtec_anomaly_detection/bottle/images \
    --output_dir    outputs/inference_bottle \
    --num_prototypes 30 --memory_bank_size 10
```

Writes the anomaly map of every image for the four fusion methods (`anomaly_maps_<method>/`), heatmaps and a metrics file (pixel accuracy, F1, IoU per method). `crossDomainTestVisa_inference.py` does the same for a VisA object.

### Re-evaluation

```bash
cd evaluation
python eval_standard.py --tag mvtec_11-1            # all feature sources, one inference, standard protocol
python eval_standard.py --tag mvtec_11-1_dino448 --dino_res 448 --configs dino_proto,dino_knn
python ckpt_check.py mvtec bottle mvtec_11-1 <checkpoint folder>   # provenance check against the stored results
python paper/x1_numbers.py && python paper/derived_numbers.py     # tables and derived numbers of the follow-up paper, from the released result files
```

See [`evaluation/README.md`](evaluation/README.md) for the full list of runs, the production-crop experiments and the scripts that generate the numbers and figures of the follow-up paper.

## Repository structure

| File | Content |
|:--|:--|
| `hieraAdapter.py` | hierarchical adapter on the four Hiera-H stages |
| `dinov2Projection.py` | DINOv2 → Hiera channel projection; `load_dinov2_vits14()`; `TORCH_HUB_DIR` |
| `hieraDecoder.py` | hierarchical decoder (U-Net type) |
| `run_info.py` | labels of the training summary file of every run (`combination_summary.txt`), read in English and in the original Chinese |
| `crossDomainTest4.py`, `crossDomainTest4_single_decoder.py` | training and evaluation core: multi-task decoders / one shared decoder |
| `crossDomainTest5.py`, `crossDomainTest6.py` | the same with the pseudo-labelling head, for one / several unlabelled targets |
| `crossDomainTestVisa.py` | the core for VisA objects |
| `train_*.py` | the drivers listed under *Training* |
| `evaluate_all_models*.py`, `evaluateVisa_all_models.py` | memory-bank inference over a folder of trained runs (metrics of the preprint) |
| `visualize_clusters.py`, `visualize_clusters2.py` | Sinkhorn K-means prototypes, U-Map visualisation |
| `crossDomainTest4_inference.py`, `crossDomainTestVisa_inference.py` | inference on one target category from the command line |
| `prepare_data.py` | arranges the official MVTec-AD and VisA releases |
| `clean_mvtec_dataset.py` | the helper that produced the original MVTec-AD copy (superseded by `prepare_data.py`) |
| `evaluation/` | re-evaluation and production-data study: scripts, result files, numbers of the follow-up paper |
| `assets/` | figures of this README |
| `CHANGES.md`, `evaluation/CHANGES.md` | every change made to the original research and evaluation code for this release (paths, command line, loading of the frozen encoders; comments, docstrings and messages translated into English; no numerical code) |

Trained checkpoints are not part of the repository (51 MB per single-decoder run, 356 MB per multi-task run, twelve runs per setting).

## Citation

If you use NexViTAD in your work, please cite the preprint:

```bibtex
@article{mu2025nexvitad,
  title   = {NexViTAD: Few-shot Unsupervised Cross-Domain Defect Detection via Vision Foundation Models and Multi-Task Learning},
  author  = {Mu, Tianwei and Duan, Feiyu and Zhou, Bo and Yuan, Mingzhe and Wang, Wenhong and Xue, Dan},
  journal = {arXiv preprint arXiv:2507.07579},
  year    = {2025}
}
```

The re-evaluation and the production-data study are described in *“Reference-library coverage, purity and currency limit few-shot cross-domain defect detection on a production line”* (preprint; arXiv identifier to be added).

## Acknowledgements

Built on [Hiera](https://github.com/facebookresearch/hiera) and [DINOv2](https://github.com/facebookresearch/dinov2) by Meta AI. The production data were provided by AKM Meadville.

## License

The code is released under the [MIT License](License). The datasets keep the licences of their owners: MVTec-AD CC BY-NC-SA 4.0 (non-commercial), VisA CC BY 4.0.
