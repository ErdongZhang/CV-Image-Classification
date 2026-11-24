#!/usr/bin/env python3
"""
Dataset sanity check.
Verifies dataset paths, class folders and DataLoader output.
"""
import os
import sys

# Get the directory of this script
script_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(script_dir)  # Switch to the project directory

from config import DATA_DIR, TRAIN_DIR, VAL_DIR, CLASS_NAMES, NUM_CLASSES

print("=" * 60)
print("Dataset configuration check")
print("=" * 60)

# Check paths
print(f"\n📁 Dataset paths:")
print(f"   DATA_DIR:   {DATA_DIR}")
print(f"   Training:   {TRAIN_DIR}")
print(f"   Validation: {VAL_DIR}")

# Check whether the directories exist
if os.path.exists(TRAIN_DIR):
    print(f"\n✅ Training directory exists")
    train_classes = os.listdir(TRAIN_DIR)
    print(f"   Number of classes: {len(train_classes)}")
    print(f"   Classes: {train_classes}")
else:
    print(f"\n❌ Training directory does not exist: {TRAIN_DIR}")

if os.path.exists(VAL_DIR):
    print(f"\n✅ Validation directory exists")
    val_classes = os.listdir(VAL_DIR)
    print(f"   Number of classes: {len(val_classes)}")
else:
    print(f"\n❌ Validation directory does not exist: {VAL_DIR}")

# Try loading
try:
    from utils.dataset import load_datasets
    print(f"\n🔄 Trying to load the dataset...")
    train_loader, val_loader, info = load_datasets(return_info=True, verbose=False)

    print(f"\n✅ Data loaded successfully!")
    print(f"   Training samples:   {info['train_size']}")
    print(f"   Validation samples: {info['val_size']}")
    print(f"   Number of classes:  {info['num_classes']}")

    # Fetch one batch as a test
    images, labels = next(iter(train_loader))
    print(f"   Batch shape: {images.shape}")

    print("\n" + "=" * 60)
    print("✅ Dataset check passed")
    print("=" * 60)

except Exception as e:
    print(f"\n❌ Failed to load data: {e}")
    import traceback
    traceback.print_exc()
