"""
Global configuration file
Centralized management of all hyperparameters and path settings
"""

# ==================== Dataset configuration ====================
DATA_DIR = "./data"  # Dataset root directory (relative to the project root)
TRAIN_DIR = f"{DATA_DIR}/training"
VAL_DIR = f"{DATA_DIR}/validation"

# Class mapping (10 monkey species)
CLASS_NAMES = [
    'mantled_howler',       # Mantled howler
    'patas_monkey',         # Patas monkey
    'bald_uakari',          # Bald uakari
    'japanese_macaque',     # Japanese macaque
    'pygmy_marmoset',       # Pygmy marmoset
    'white_headed_capuchin',# White-headed capuchin
    'silvery_marmoset',     # Silvery marmoset
    'common_squirrel_monkey',# Common squirrel monkey
    'black_headed_night_monkey',# Black-headed night monkey
    'nilgiri_langur'        # Nilgiri langur
]
NUM_CLASSES = 10

# ==================== Training hyperparameters ====================
BATCH_SIZE = 64
NUM_EPOCHS = 10
LEARNING_RATE = 1e-3  # Training from scratch
PRETRAINED_LR = 1e-4  # Fine-tuning a pretrained model
WEIGHT_DECAY = 1e-4   # L2 regularization

# ==================== Data augmentation parameters ====================
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]  # ImageNet normalization
STD = [0.229, 0.224, 0.225]

# ==================== Model selection ====================
AVAILABLE_MODELS = ['simplecnn', 'alexnet', 'vgg16', 'resnet18']

# ==================== Transfer learning switch ====================
USE_PRETRAINED = True  # True: use pretrained weights, False: train from scratch
FINETUNE_STRATEGY = 'B'  # 'A': freeze entire backbone, 'B': freeze shallow layers, 'C': unfreeze all parameters

# ==================== Device configuration ====================
import torch
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

NUM_WORKERS = 0 # Keep 0 when the data lives on a Windows drive

# ==================== Save paths ====================
CHECKPOINT_DIR = "./checkpoints"
LOG_DIR = "./logs"

# ==================== Learning rate scheduling ====================
LR_STEP_SIZE = 7   # Decay every 7 epochs (must be < NUM_EPOCHS to take effect)
LR_GAMMA = 0.1     # Learning rate decay factor
