# Re-evaluation (`evaluation/`)

Code and result files of the follow-up study: NexViTAD is re-evaluated under the standard few-shot cross-domain protocol
against its own frozen encoders, and the encoders are then compared on production data. The scripts use the research code
at the root of this repository (`hieraAdapter.py`, `dinov2Projection.py`, `hieraDecoder.py`), the trained checkpoints under
`outputs*/` and the benchmarks under `dataset/` (see the README of the repository for the folder layout). They were run with
Python 3.9, PyTorch 2.0 and one 8 GB GPU, one job at a time.

The result files of every run reported in the paper are included (`results/`, `fpc/`), so the tables and figures can be
regenerated without the checkpoints or the production data. `ckpt_check.py` recomputes five memory-bank draws of one
category with one checkpoint and prints them next to the stored values (provenance check, run it after re-training).

## Settings

| Environment variable | Meaning | Default |
|:--|:--|:--|
| `TORCH_HUB_DIR` | folder of the torch.hub cache: encoder code and weights, as in the training scripts | torch's own cache |
| `MVTEC_TRAIN_DIR`, `MVTEC_TEST_DIR` | the two MVTec-AD folders of the repository layout | `dataset/Train/mvtec_anomaly_detection`, `dataset/Test/mvtec_anomaly_detection` |
| `VISA_DIR` | the **official** VisA release with `split_csv/1cls.csv` (the re-evaluation follows the official split) | `dataset/VisA_20220922` |
| `FPC_DIR` | production crops (not public): `manifest.csv`, `images/`, `labels/`, `ok_negatives_manifest.csv` | `实际缺陷图像/` |

## Public benchmarks

```bash
cd evaluation
python eval_standard.py --tag mvtec_11-1                                            # single-decoder checkpoints (11 source / 1 target), all feature sources
python eval_standard.py --tag mvtec_11-1_mtl_pseudo_v2 --ckpt_glob "outputs_traverse1/training_*"   # multi-task decoders with pseudo-labels
python eval_standard.py --dataset visa --tag visa_11-1 --ckpt_glob "<one run per held-out VisA object>"
python eval_standard.py --tag mvtec_11-1_dino448 --dino_res 448 --configs dino_proto,dino_knn        # DINOv2 at 448 px
python eval_standard.py --tag mvtec_11-1_dino448_noblur --dino_res 448 --no_blur --configs dino_proto,dino_knn
python pub_linear.py --dataset mvtec --tag mvtec_11-1_linear                          # linear read-out of the frozen DINOv2 tokens
```

Protocol of `eval_standard.py`: official MVTec-AD / VisA split, memory bank of K = 10 normal *train* images of the held-out
target, five seeded draws, every official test image (normal and all defect types) scored, AUPRO integrated up to
FPR = 0.3. Every feature source is scored under one inference: the adapted features of a NexViTAD checkpoint (`trained_*`),
the frozen Hiera-H + DINOv2 features (`frozen_*`), DINOv2 alone (`dino_*`), Hiera alone (`hiera_*`), each with Sinkhorn
K-means prototypes (`*_proto`) or patch nearest neighbours (`*_knn`). `*_results.json` holds every draw,
`*_summary.json` / `.md` the means, `*_per_category.csv` the twelve targets.

## Production crops

| Script | What it does | Output |
|:--|:--|:--|
| `fpc_extract.py`, `fpc_gap.py`, `fpc_pair.py` | crop statistics; confound diagnostics (linear probe, low-level statistics, JPEG re-encoding); pairing of defect crops with normal images | `fpc/features_global.npz`, `fpc/pairing_top5.csv` |
| `fpc_windows.py` | paired-window protocol (OK / NG / placebo windows of every crop), cosine nearest-neighbour scoring against reference libraries of normal windows; `--res 224\|448`, `--feat dino_s\|hiera1\|hiera2`; `--rescore_from` recomputes the box-dependent fields | `fpc/paired_windows_*.json`, `fpc/cache_*` |
| `fpc_fused.py` | adapted against frozen NexViTAD features on the same windows (`--sources`, `--ckpts name=folder`, `--libs self_ok10,self_ok50,public200`); saves per-crop scores, the basis of the bootstrap intervals | `fpc/fused_res224_*.json`, `fpc/fused_scores/` |
| `fpc_drift.py` | currency of the reference library: a fixed first-month library against monthly rebuilt ones | `fpc/drift_res224.json` |
| `fpc_qualitative.py`, `fpc_report.py` | qualitative sheets and the summary report | `fpc/*.png`, `fpc/*.md` |
| `run_x1.sh`, `run_x1_de.sh` | the runs of the paper: 400 crops per class and five main classes for six feature sources, twelve checkpoints with 100 crops, the public library for the same feature sources | as above |

```bash
python fpc_windows.py --res 224          # then --res 448, --feat hiera1, --feat hiera2
python fpc_fused.py --sources dino_s,dino_blur,hiera,frozenHD --classes 0,1,2,3,4 --libs self_ok10,self_ok50 --seeds 5 --max_crops 400 --tag _x1
bash run_x1.sh && bash run_x1_de.sh       # all runs of the paper, in order
```

## Numbers and figures of the paper (`paper/`)

`paper/numbers.json` holds every number the text quotes, under a dotted key (`pub.mvtec_11-1.trained_knn.img_auc`,
`fpc.x1.dino_s.self_ok50.mean5.img_auc`, `derived.x1.max_abs_change`, …); the tables and figures are generated from it.

| Script | Needs | Writes |
|:--|:--|:--|
| `collect.py` | `results/*.json`, `fpc/*.json`, and the crop manifest (`FPC_DIR`) for the data table | `numbers.json`, `tables/*.md` |
| `x1_numbers.py` | `fpc/fused_res224_x1*.json`, `fpc/fused_scores/` (released) | bootstrap intervals, `derived.x1.*`, Tables S7 / S8 |
| `derived_numbers.py` | `numbers.json`, `diag_gap.log`, `similarity_hist.json`, `localisation.json` (released) | `derived.*`, `diag.*`, `loc.*` |
| `make_figures.py` | `numbers.json`; the production feature caches for the qualitative panels | `figures/` |
| `make_si.py` | GPU and the production crops (localisation of the most anomalous token) | supplementary-only tables and `localisation.json` |

Run them in this order (`collect.py` rewrites `numbers.json`). The released `numbers.json` is the complete file of the paper, so `x1_numbers.py` and `derived_numbers.py` reproduce the tables of the production-crop comparison from the released files alone; the other steps need the production data (the files `localisation.json`, `similarity_hist.json` and `diag_*.log` are their stored outputs). The scripts that turned the markdown sources into the Word, LaTeX and arXiv documents (pandoc, TeX Live, EndNote) and the manuscript sources themselves are not part of the release.

Reproducibility notes: the Gaussian blur that NexViTAD applies to the DINOv2 input is random in the original pipeline and
is seeded per image file here (`eval_standard.read_item`); library draws use `random.Random(1000 * seed + 17)`; the
bootstrap intervals of the production-crop comparison resample crops within classes (seed 0). `CHANGES.md` lists the
changes made to the scripts for this release.
