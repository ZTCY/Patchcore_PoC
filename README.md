# PatchCore PoC

Self-contained PatchCore implementation for anomaly detection, aligned with the [official Amazon Science repository](https://github.com/amazon-science/patchcore-inspection). Runs end-to-end in a single Jupyter notebook — Colab or local.

## What's Inside

| File | Description |
|------|-------------|
| `patchcore_poc.ipynb` | All-in-one notebook: model, training, inference, visualization |
| `requirements.txt` | Python dependencies |
| `dataset/packaging/` | Custom industrial packaging dataset |
| `output/packaging_model/` | Trained model artifacts (FAISS index + params) |
| `output/visualizations/` | Anomaly heatmap samples (23 test images) |
| `results/packaging_results.json` | Evaluation metrics |

## Quick Start

### Google Colab
1. Open `patchcore_poc.ipynb` in Colab
2. Set Kaggle API key in Cell 6 (skip if using custom dataset)
3. Run all cells

### Local
```bash
pip install -r requirements.txt
jupyter notebook patchcore_poc.ipynb
```

## Overview

PatchCore (Roth et al., CVPR 2022) detects anomalies by comparing patch-level features of a test image against a condensed memory bank of nominal patch features — fully unsupervised, no defect labels needed for training.

## Architecture

All core modules are implemented as standalone classes in a single notebook cell, directly aligned with the official repo:

| Module | Class | Official |
|--------|-------|----------|
| Feature extraction | `NetworkFeatureAggregator` + `ForwardHook` | `common.py` |
| Nearest-neighbor search | `FaissNN` (`IndexFlatL2`) | `common.py` |
| Anomaly scoring | `NearestNeighbourScorer` | `common.py` |
| Coreset subsampling | `ApproximateGreedyCoresetSampler` | `sampler.py` |
| Patch creation | `PatchMaker` | `patchcore.py` |
| Heatmap generation | `RescaleSegmentor` | `common.py` |
| Multi-layer merging | `ConcatMerger` / `AverageMerger` | `common.py` |
| Feature preprocessing | `Preprocessing` + `Aggregator` | `common.py` |
| Main pipeline | `PatchCore` | `patchcore.py` |

### Pipeline

```
Training                          Inference
────────                          ────────
Normal Images                     Test Image
  │                                 │
  ▼                                 ▼
WideResNet-50 (layer2 + layer3)   WideResNet-50 (layer2 + layer3)
  │                                 │
  ▼                                 ▼
PatchMaker (3×3 patches)          PatchMaker (3×3 patches)
  │                                 │
  ▼                                 ▼
Preprocessing + Aggregator        Preprocessing + Aggregator
  │                                 │
  ▼                                 ▼
ApproximateGreedyCoreset (1%)     FaissNN.search()
  │                                 │
  ▼                           ┌─────┴─────┐
Memory Bank (FAISS IndexFlatL2) │              │
                              Image Score   Pixel Heatmap
                              (iterative    (bilinear +
                               max)          Gaussian σ=4)
```

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `backbone` | `wideresnet50` | Backbone network |
| `layers` | `["layer2", "layer3"]` | Feature extraction layers |
| `coreset_ratio` | `0.01` | Memory bank retention (1%) |
| `nn_neighbors` | `1` | Nearest neighbors for scoring |
| `patchsize` | `3` | Patch kernel size |
| `patchstride` | `1` | Patch stride |
| `resize` / `imagesize` | `256` / `224` | Input preprocessing |
| `pretrain_embed_dimension` | `1024` | Per-layer feature dim |
| `target_embed_dimension` | `1024` | Final aggregated dim |

## Results

### MVTec AD (Baseline)

| Category | Image AUROC | Pixel AUROC | Coreset |
|----------|------------|-------------|---------|
| bottle | 1.0000 | 0.9852 | 1% |

### Custom Industrial Packaging

| Category | Image AUROC | Pixel AUROC | Train | Test | Anomalies |
|----------|------------|-------------|-------|------|-----------|
| packaging | 0.5000 | 0.5000 | 100 | 23 | 23 |

> ⚠️ Current AUROC at random baseline — likely a domain gap. Adjust `coreset_ratio`, `nn_neighbors`, or consider per-category backbones for custom datasets.

### Paper Baseline (MVTec AD, 15-category mean)

| Coreset | Image AUROC | Pixel AUROC |
|---------|------------|-------------|
| 1% | 99.1% | 97.7% |
| 10% | 99.6% | 98.4% |

## Custom Dataset Structure

```
dataset/
└── {category}/
    ├── train/
    │   └── good/          ← Normal (defect-free) images
    └── test/
        ├── good/          ← Normal test images
        └── defect/        ← Anomalous test images
```

Set `CONFIG["category"]` to your folder name and run — no code changes needed.

## Differences from Official Repo

- **Single-model, single-notebook**: No multi-backbone ensemble or CLI — everything in one `.ipynb`
- **Simplified backbone loader**: Only WideResNet-50 and ResNet-50 (not the full 33-model registry)
- **`predict_with_normalization`**: Splits raw patch scores from min-max-normalized image scores, preventing heatmap double-scaling — this fixed the pixel-AUROC = 0.5 issue on MVTec
- **Local + Colab dual runtime**: Auto-detects environment; local mode reads from local `dataset/`, Colab mode downloads MVTec via kagglehub

## References

- **Paper**: Roth et al. *"Towards Total Recall in Industrial Anomaly Detection."* CVPR 2022 — [arXiv:2106.08265](https://arxiv.org/abs/2106.08265)
- **Official Repo**: [amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection)
- **MVTec AD**: [mvtec.com/company/research/datasets/mvtec-ad](https://www.mvtec.com/company/research/datasets/mvtec-ad)

## License

The notebook code is licensed under [Apache 2.0](LICENSE). See also the [upstream PatchCore implementation](https://github.com/amazon-science/patchcore-inspection).

The code license does not cover the packaging images or visualizations. No separate reuse permission is documented for these samples. The optional MVTec AD dataset is subject to its own terms.
