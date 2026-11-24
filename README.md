# 10 Monkey Species Image Classification

A PyTorch image classification pipeline for the Kaggle **10 Monkey Species** dataset. It provides reference implementations of four CNN architectures, ImageNet weight transfer with configurable fine-tuning strategies, a reusable training and evaluation module, and Grad-CAM visualization for model interpretability.

## Features

- **Model implementations**: CNN (baseline, class `SimpleCNN`), AlexNet, VGG16 and ResNet18, built on `nn.Module` with layer names that mirror `torchvision` for direct weight loading
- **Transfer learning**: key- and shape-matched loading of ImageNet weights, plus three layer-freezing strategies
- **Training module**: Adam optimizer, StepLR schedule, best-checkpoint selection, accuracy / weighted F1 / classification report / confusion matrix
- **Interpretability**: dependency-free Grad-CAM implementation with automatic target-layer selection
- **Benchmarking**: side-by-side comparison of accuracy, F1, training time and parameter count

## Project Structure

```
monkey_classification/
├── 01_single_model.ipynb      # Single-model pipeline: CNN vs. fine-tuned ResNet18
├── 02_comparison.ipynb        # Four-model benchmark
├── models/
│   ├── custom_cnn.py          # CNN baseline (`SimpleCNN`)
│   ├── alexnet.py             # AlexNet
│   ├── vgg.py                 # VGG16
│   ├── resnet.py              # ResNet18
│   └── pretrained_loader.py   # Pretrained weight loading and freezing strategies
├── utils/
│   ├── dataset.py             # Transforms and DataLoaders
│   ├── trainer.py             # Training loop and evaluation
│   └── visualize.py           # Plotting and Grad-CAM
├── config.py                  # Global configuration
├── test_dataset.py            # Dataset sanity check
└── requirements.txt
```

## Dataset

[10 Monkey Species](https://www.kaggle.com/datasets/slothkong/10-monkey-species): 1,369 images of 10 primate species (1,097 training / 272 validation).

| Label | Species |
|-------|---------|
| n0 | mantled_howler |
| n1 | patas_monkey |
| n2 | bald_uakari |
| n3 | japanese_macaque |
| n4 | pygmy_marmoset |
| n5 | white_headed_capuchin |
| n6 | silvery_marmoset |
| n7 | common_squirrel_monkey |
| n8 | black_headed_night_monkey |
| n9 | nilgiri_langur |

Expected layout (configurable via `DATA_DIR` in `config.py`):

```
data/
├── training/
│   ├── n0/ … n9/
└── validation/
    ├── n0/ … n9/
```

## Installation

```bash
cd monkey_classification
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision          # choose the build matching your CUDA version
pip install -r requirements.txt
```

Verify the dataset setup:

```bash
python test_dataset.py
```

## Usage

| Notebook | Purpose |
|----------|---------|
| `01_single_model.ipynb` | Data pipeline, CNN trained from scratch vs. ResNet18 fine-tuned, evaluation and Grad-CAM |
| `02_comparison.ipynb` | Trains and benchmarks all four models; writes figures and a CSV summary to `results/comparison/` |

The modules can also be used directly:

```python
from config import *
from models.resnet import ResNet18
from models.pretrained_loader import load_pretrained_weights, freeze_backbone
from utils.dataset import load_datasets
from utils.trainer import train_model

train_loader, val_loader = load_datasets()
model = load_pretrained_weights(ResNet18(num_classes=NUM_CLASSES), 'resnet18')
model = freeze_backbone(model, 'resnet18', strategy='B').to(DEVICE)
model, history = train_model(model, train_loader, val_loader, use_pretrained=True)
```

## Configuration

Key settings in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `DATA_DIR` | `./data` | Dataset root |
| `BATCH_SIZE` | 64 | Batch size |
| `NUM_EPOCHS` | 10 | Training epochs |
| `LEARNING_RATE` | 1e-3 | Learning rate for models trained from scratch |
| `PRETRAINED_LR` | 1e-4 | Learning rate for fine-tuning |
| `WEIGHT_DECAY` | 1e-4 | L2 regularization |
| `LR_STEP_SIZE` / `LR_GAMMA` | 10 / 0.1 | StepLR schedule |
| `USE_PRETRAINED` | `True` | Load ImageNet weights for AlexNet, VGG16, ResNet18 |
| `FINETUNE_STRATEGY` | `'B'` | Layer-freezing strategy (see below) |
| `NUM_WORKERS` | 0 | DataLoader workers (use 0 on Windows) |

### Fine-tuning strategies

| Strategy | Trainable parameters | Recommended for |
|----------|----------------------|-----------------|
| A | Classification head only | Very small datasets (< 100 images per class) |
| B | Deeper layers + head (ResNet18: `layer3`, `layer4`, `fc`; VGG16/AlexNet: later `features` layers + `classifier`) | Default |
| C | All parameters | Larger datasets (> 500 images per class) |

## Benchmark

Reference run from `02_comparison.ipynb`: 10 epochs, strategy B, ImageNet-pretrained weights for AlexNet, VGG16 and ResNet18; `SEED = 42`, `NUM_WORKERS = 0`, CUDA GPU, PyTorch 2.15.0+cu132.

| Model | Parameters | Best val. accuracy | Best weighted F1 | Training time |
|-------|-----------:|-------------------:|-----------------:|--------------:|
| CNN (from scratch) | 108.5M | 0.3750 | 0.3485 | 8m 05s |
| AlexNet | 57.0M | 0.9596 | 0.9599 | 6m 10s |
| VGG16 | 134.3M | 0.9963 | 0.9963 | 16m 35s |
| ResNet18 | 11.2M | 0.9890 | 0.9890 | 6m 06s |

**Reproducibility:** every random number generator is reset with `SEED` before each model is created, and cuDNN runs in deterministic mode. Re-running the notebook top to bottom (Restart Kernel → Run All) on the same machine and software reproduces the accuracy and F1 values exactly; only the training time varies. A different GPU, PyTorch/CUDA version or `NUM_WORKERS` value gives different numbers.

## Troubleshooting

| Issue | Resolution |
|-------|------------|
| DataLoader errors with `num_workers > 0` on Windows | Set `NUM_WORKERS = 0` |
| Unexpectedly low validation accuracy | Ensure evaluation runs under `model.eval()` and `torch.no_grad()` |
| Loss diverges when fine-tuning | Use the lower `PRETRAINED_LR` (1e-4) |
| Memory growth when running Grad-CAM repeatedly | Call `grad_cam.remove_hooks()` after use |
| Key mismatch when loading weights | Keep layer names identical to `torchvision`, or load with `strict=False` |

## References

- He et al., *Deep Residual Learning for Image Recognition*, 2015 — [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- Simonyan & Zisserman, *Very Deep Convolutional Networks for Large-Scale Image Recognition*, 2014 — [arXiv:1409.1556](https://arxiv.org/abs/1409.1556)
- Krizhevsky et al., *ImageNet Classification with Deep Convolutional Neural Networks*, 2012 — [NeurIPS](https://papers.nips.cc/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html)
- Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, 2017 — [arXiv:1610.02391](https://arxiv.org/abs/1610.02391)
- [PyTorch documentation](https://pytorch.org/docs/) · [torchvision models](https://pytorch.org/vision/stable/models.html)

## License

The code is provided for research and educational use. The dataset is subject to the terms of its original providers on Kaggle.
