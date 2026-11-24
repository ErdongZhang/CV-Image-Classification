# Camera-Trap Species Identification: How Much Can Be Automated?

> Work in progress. The full case study (results, recommendations, limitations) is added once the experiments are complete.

## Business problem

A conservation team collects camera-trap photos of primates; experts identify the species by hand, which is slow and expensive. This project answers three questions:

1. **How many images need to be labelled** to reach a useful accuracy? (learning curve)
2. **What share of photos can be identified automatically** at a required accuracy, with the uncertain rest routed to an expert? (confidence threshold, coverage vs. accuracy)
3. **Which model should be deployed**, given accuracy, uncertainty, speed and size? (model comparison)

Data: the Kaggle [10 Monkey Species](https://www.kaggle.com/datasets/slothkong/10-monkey-species) dataset (1,369 images, 10 species).

## Candidate models

Each candidate stands for one trade-off:

| Model | Trade-off | Training |
|---|---|---|
| EfficientNet-B0 (5.3M params) | deployment cost (edge device) | fine-tune, early stages frozen (98% of weights trained) |
| ConvNeXt-Tiny (28.6M params) | accuracy ceiling | fine-tune, early stages frozen (96% of weights trained) |
| DINOv2 ViT-S/14 (21.6M params) | labelling cost | frozen self-supervised backbone, linear head on cached features |

## Data audit findings

- **21.7% of the official test images (59 / 272) also appear in the official training set** (same photo, re-cropped or re-watermarked), found with perceptual hashing and checked by eye. Leaving them in would inflate test accuracy.
- Handling: the official test set is kept unchanged; the 65 training images that copy a test image are removed; train/val is split by duplicate group. Every result is reported on the full test set (comparable with published numbers) and on the 213 clean test images.
- The "Train Images" column of `monkey_labels.txt` counts training **plus** validation images.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install -e .
```

Download the dataset into `data/` (`data/training/`, `data/validation/`, `data/monkey_labels.txt`).

## Usage

```bash
python scripts/prepare_data.py        # resize once, write data/processed/manifest.csv
python scripts/check_duplicates.py    # leakage report -> reports/duplicates.csv
python scripts/train.py --config configs/convnext_tiny.yaml --seeds 0 1 2
python scripts/train.py --config configs/dinov2_vits14.yaml \
    --set data.train_fraction=0.1 --name lc_dinov2_f0.1     # learning-curve point
pytest                                 # 49 tests, ~1 min on CPU
```

Each run writes `runs/<name>/seed<k>/`: resolved config, per-epoch history, metrics (accuracy with bootstrap 95% CI, macro F1, calibration error, latency, model size) and the softmax probabilities of every validation and test image, so all analyses run without retraining.

## Evaluation protocol

| Split | Images | Used for |
|---|---:|---|
| train | 884 | training |
| val | 148 | epoch selection, confidence-threshold selection |
| test | 272 (213 clean) | final evaluation only |

Runs are deterministic for a given seed (seeded RNGs, deterministic cuDNN); model comparisons use several seeds.

## Project structure

```
src/monkeyclf/     config, data (prep, de-duplication, splits), models, training engine, metrics
scripts/           prepare_data.py, check_duplicates.py, train.py
configs/           one YAML per candidate model
tests/             pytest suite on a synthetic dataset
reports/           data audit outputs
```
