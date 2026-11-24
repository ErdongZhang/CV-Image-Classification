"""
Dataset loading and preprocessing utilities
Responsibilities:
- Data augmentation pipeline design
- Dataset loading and splitting
- Exploratory data analysis (EDA)
"""
import os
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import IMG_SIZE, MEAN, STD, BATCH_SIZE, NUM_WORKERS, TRAIN_DIR, VAL_DIR


def get_transforms(train=True):
    """
    Build the preprocessing pipeline for a dataset split.

    Training set: stochastic augmentation
    - RandomResizedCrop: random crop and resize
    - RandomHorizontalFlip: random horizontal flip
    - RandomRotation: random rotation
    - ColorJitter: color jitter
    - RandomGrayscale: random grayscale
    - RandomErasing: random erasing
    - ToTensor & Normalize: normalization

    Validation set: deterministic Resize + CenterCrop + Normalize (no augmentation)

    Args:
        train: whether this is the training set

    Returns:
        A transforms.Compose object
    """
    if train:
        # Training set: full data augmentation pipeline
        return transforms.Compose([
            # Random crop and resize to the target size
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.8, 1.0)),

            # Random horizontal flip
            transforms.RandomHorizontalFlip(p=0.5),

            # Random rotation (±15 degrees)
            transforms.RandomRotation(degrees=15),

            # Color jitter: brightness, contrast, saturation, hue
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),

            # Random grayscale (10% probability)
            transforms.RandomGrayscale(p=0.1),

            # Convert to Tensor
            transforms.ToTensor(),

            # ImageNet normalization
            transforms.Normalize(mean=MEAN, std=STD),

            # Random erasing (50% probability)
            transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)),
        ])
    else:
        # Validation set: only Resize and Normalize, no augmentation
        return transforms.Compose([
            transforms.Resize(256),  # First resize to a slightly larger size
            transforms.CenterCrop(IMG_SIZE),  # Center crop
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])


def load_datasets(data_dir=None, batch_size=None, num_workers=None,
                  return_info=False, verbose=True,
                  generator=None, worker_init_fn=None):
    """
    Load the training and validation sets

    Args:
        data_dir: dataset root directory, defaults to the config setting
        batch_size: batch size
        num_workers: number of data loading workers
        return_info: whether to return dataset info (number of classes, class names, etc.)
        verbose: whether to print dataset info
        generator: torch.Generator controlling the training shuffle order
            (pass a seeded generator for reproducible runs)
        worker_init_fn: function run in each DataLoader worker at start-up
            (e.g. reproducibility.seed_worker)

    Returns:
        train_loader: training DataLoader
        val_loader: validation DataLoader
        (optional) dataset_info: dataset info dictionary
    """
    # Use the default configuration
    if data_dir is None:
        train_dir = TRAIN_DIR
        val_dir = VAL_DIR
    else:
        train_dir = os.path.join(data_dir, 'training')
        val_dir = os.path.join(data_dir, 'validation')

    if batch_size is None:
        batch_size = BATCH_SIZE
    if num_workers is None:
        num_workers = NUM_WORKERS

    # Load the datasets
    train_dataset = ImageFolder(train_dir, transform=get_transforms(train=True))
    val_dataset = ImageFolder(val_dir, transform=get_transforms(train=False))

    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        generator=generator,
        worker_init_fn=worker_init_fn
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn
    )

    if verbose:
        print("=" * 60)
        print("Dataset loaded")
        print("=" * 60)
        print(f"Training set path: {train_dir}")
        print(f"Validation set path: {val_dir}")
        print(f"Training samples: {len(train_dataset)}")
        print(f"Validation samples: {len(val_dataset)}")
        print(f"Number of classes: {len(train_dataset.classes)}")
        print(f"Batch size: {batch_size}")
        print(f"Training batches: {len(train_loader)}")
        print(f"Validation batches: {len(val_loader)}")

    if return_info:
        # Collect dataset info
        dataset_info = {
            'num_classes': len(train_dataset.classes),
            'class_names': train_dataset.classes,
            'class_to_idx': train_dataset.class_to_idx,
            'train_size': len(train_dataset),
            'val_size': len(val_dataset),
            'train_loader': train_loader,
            'val_loader': val_loader
        }
        return train_loader, val_loader, dataset_info

    return train_loader, val_loader


def analyze_class_distribution(dataset, class_names=None, save_path=None):
    """
    Analyze and visualize the class distribution

    Args:
        dataset: ImageFolder dataset
        class_names: list of class names (optional)
        save_path: save path (optional)

    Returns:
        class_counts: number of samples per class
    """
    # Count samples per class
    targets = np.array(dataset.targets)
    class_counts = np.bincount(targets)

    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # Left: bar chart
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(class_counts))]

    colors = plt.cm.tab10(np.linspace(0, 1, len(class_counts)))
    axes[0].bar(range(len(class_counts)), class_counts, color=colors)
    axes[0].set_xlabel('Class', fontsize=12)
    axes[0].set_ylabel('Number of samples', fontsize=12)
    axes[0].set_title('Class Distribution (Bar Chart)', fontsize=14)
    axes[0].set_xticks(range(len(class_counts)))
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')

    # Show the value on top of each bar
    for i, count in enumerate(class_counts):
        axes[0].text(i, count + 1, str(count), ha='center', va='bottom', fontsize=10)

    # Right: pie chart
    axes[1].pie(class_counts, labels=class_names, autopct='%1.1f%%',
                colors=colors, startangle=90)
    axes[1].set_title('Class Distribution (Pie Chart)', fontsize=14)
    axes[1].axis('equal')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Class distribution chart saved to: {save_path}")

    plt.show()

    return class_counts


def visualize_augmentation(dataset, num_samples=4, save_path=None):
    """
    Visualize the effect of data augmentation

    Apply augmentation to the same image multiple times to show its randomness

    Args:
        dataset: dataset
        num_samples: number of augmentations per image
        save_path: save path
    """
    # Pick one image
    img_path, label = dataset.samples[0]
    original_img = Image.open(img_path).convert('RGB')

    # Apply augmentation multiple times
    augmented_imgs = []
    transform = get_transforms(train=True)

    for _ in range(num_samples):
        aug_img = transform(original_img)
        # De-normalize for visualization
        aug_img = aug_img.clone()
        for t, m, s in zip(aug_img, MEAN, STD):
            t.mul_(s).add_(m)
        augmented_imgs.append(aug_img)

    # Visualize
    fig, axes = plt.subplots(1, num_samples + 1, figsize=(4 * (num_samples + 1), 4))

    # Original image
    axes[0].imshow(original_img)
    axes[0].set_title('Original image', fontsize=12)
    axes[0].axis('off')

    # Augmented images
    for i, aug_img in enumerate(augmented_imgs):
        axes[i + 1].imshow(aug_img.permute(1, 2, 0).numpy())
        axes[i + 1].set_title(f'Augmented {i + 1}', fontsize=12)
        axes[i + 1].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Data augmentation figure saved to: {save_path}")

    plt.show()


if __name__ == '__main__':
    # Test data loading
    train_loader, val_loader, info = load_datasets(return_info=True)

    print("\nClass info:")
    for name, idx in info['class_to_idx'].items():
        print(f"  {idx}: {name}")

    # Test one batch
    images, labels = next(iter(train_loader))
    print(f"\nShape of one batch: images {images.shape}, labels {labels.shape}")
