"""
Model training and evaluation utilities
Responsibilities:
- Training loop implementation
- Validation and evaluation
- Learning rate scheduling
"""
import os
import time
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import numpy as np
from tqdm import tqdm
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NUM_EPOCHS, LEARNING_RATE, PRETRAINED_LR, WEIGHT_DECAY, LR_STEP_SIZE, LR_GAMMA, DEVICE, CHECKPOINT_DIR


def train_one_epoch(model, dataloader, criterion, optimizer, device, epoch, num_epochs,
                    show_progress=True):
    """
    Train for one epoch

    Runs one pass over the dataloader and updates the model in place.

    Args:
        model: model
        dataloader: training data loader
        criterion: loss function
        optimizer: optimizer
        device: device
        epoch: current epoch
        num_epochs: total number of epochs
        show_progress: whether to display a tqdm progress bar

    Returns:
        epoch_loss: average loss
        epoch_acc: accuracy
    """
    model.train()  # Switch to training mode

    running_loss = 0.0
    running_corrects = 0
    total_samples = 0

    # Use tqdm to show a progress bar
    pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]',
                disable=not show_progress)

    for inputs, labels in pbar:
        inputs = inputs.to(device)
        labels = labels.to(device)

        # Optimization step
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        # Running metrics
        _, preds = torch.max(outputs, 1)
        running_loss += loss.item() * inputs.size(0)
        running_corrects += torch.sum(preds == labels.data).item()
        total_samples += inputs.size(0)

        # Update the progress bar
        pbar.set_postfix({
            'loss': f'{running_loss/total_samples:.4f}',
            'acc': f'{running_corrects/total_samples:.4f}'
        })

    epoch_loss = running_loss / total_samples
    epoch_acc = running_corrects / total_samples

    return epoch_loss, epoch_acc


def evaluate(model, dataloader, criterion, device, class_names=None, show_progress=True):
    """
    Evaluate the model

    Args:
        model: model
        dataloader: validation data loader
        criterion: loss function
        device: device
        class_names: list of class names
        show_progress: whether to display a tqdm progress bar

    Returns:
        eval_loss: average loss
        eval_acc: accuracy
        f1: weighted F1 score
        report: classification report (dict)
        cm: confusion matrix
        all_preds: all predictions
        all_labels: all ground-truth labels
    """
    model.eval()  # Switch to evaluation mode

    running_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():  # Don't compute gradients
        for inputs, labels in tqdm(dataloader, desc='Evaluating', disable=not show_progress):
            inputs = inputs.to(device)
            labels = labels.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Prediction
            _, preds = torch.max(outputs, 1)

            # Statistics
            running_loss += loss.item() * inputs.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Compute metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    eval_loss = running_loss / len(all_labels)
    eval_acc = np.mean(all_preds == all_labels)
    f1 = f1_score(all_labels, all_preds, average='weighted')

    # Classification report
    if class_names is None:
        class_names = [f'Class {i}' for i in range(len(np.unique(all_labels)))]
    report = classification_report(all_labels, all_preds, target_names=class_names,
                                    output_dict=True, zero_division=0)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)

    return eval_loss, eval_acc, f1, report, cm, all_preds, all_labels


def train_model(model, train_loader, val_loader, num_epochs=None,
                learning_rate=None, device=None, use_pretrained=False,
                save_best=True, checkpoint_dir=None, verbose=True, show_progress=True):
    """
    The complete training pipeline

    Includes:
    - Training loop
    - Validation and evaluation
    - Learning rate scheduling
    - Saving the best model

    Args:
        model: model
        train_loader: training data loader
        val_loader: validation data loader
        num_epochs: number of training epochs
        learning_rate: learning rate
        device: device
        use_pretrained: whether a pretrained model is used
        save_best: whether to save the best model
        checkpoint_dir: directory for saving checkpoints
        verbose: whether to print per-epoch summaries
        show_progress: whether to display tqdm progress bars

    Returns:
        model: the trained model
        history: training history
    """
    # Default parameter values
    if num_epochs is None:
        num_epochs = NUM_EPOCHS
    if learning_rate is None:
        learning_rate = PRETRAINED_LR if use_pretrained else LEARNING_RATE
    if device is None:
        device = DEVICE
    if checkpoint_dir is None:
        checkpoint_dir = CHECKPOINT_DIR

    # Create the checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    # Only optimize trainable parameters (frozen layers have requires_grad=False)
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY
    )

    # Learning rate scheduler
    scheduler = StepLR(optimizer, step_size=LR_STEP_SIZE, gamma=LR_GAMMA)

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'lr': []
    }

    # Track the best model
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    best_epoch = 0

    # Training start time
    start_time = time.time()

    if verbose:
        print("=" * 80)
        print(f"Starting training - {num_epochs} epochs in total")
        print(f"Device: {device}")
        print(f"Learning rate: {learning_rate}")
        print(f"Optimizer: Adam (weight decay {WEIGHT_DECAY})")
        print(f"LR schedule: decay by {LR_GAMMA} every {LR_STEP_SIZE} epochs")
        print("=" * 80)

    # Training loop
    for epoch in range(num_epochs):
        if verbose:
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print("-" * 40)

        # Train for one epoch
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, num_epochs,
            show_progress=show_progress
        )

        # Validate
        val_loss, val_acc, val_f1, _, _, _, _ = evaluate(
            model, val_loader, criterion, device, show_progress=show_progress
        )

        # Learning rate scheduling
        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        # Record history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)
        history['lr'].append(current_lr)

        # Print results
        if verbose:
            print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}")
            print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")
            print(f"LR: {current_lr:.6f}")

        # Save the best model
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch + 1
            best_model_wts = copy.deepcopy(model.state_dict())

            if save_best:
                best_path = os.path.join(checkpoint_dir, 'best_model.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'best_acc': best_acc,
                }, best_path)
                if verbose:
                    print(f"Saved best model (Acc: {best_acc:.4f})")

    # Training finished
    time_elapsed = time.time() - start_time

    if verbose:
        print("\n" + "=" * 80)
        print(f"Training complete!")
        print(f"Total time: {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
        print(f"Best validation accuracy: {best_acc:.4f} (Epoch {best_epoch})")
        print("=" * 80)

    # Load the best model weights
    model.load_state_dict(best_model_wts)

    return model, history


def save_checkpoint(model, optimizer, epoch, metrics, filepath):
    """
    Save a training checkpoint

    Args:
        model: model
        optimizer: optimizer
        epoch: current epoch
        metrics: dictionary of metrics
        filepath: save path
    """
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }, filepath)


def load_checkpoint(model, optimizer, filepath):
    """
    Load a training checkpoint

    Args:
        model: model
        optimizer: optimizer
        filepath: checkpoint path

    Returns:
        model: model with loaded weights
        optimizer: optimizer with loaded state
        epoch: epoch number
        metrics: dictionary of metrics
    """
    checkpoint = torch.load(filepath)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    epoch = checkpoint['epoch']
    metrics = checkpoint['metrics']

    return model, optimizer, epoch, metrics


if __name__ == '__main__':
    print("Training utilities module")
    print("Main functions:")
    print("  - train_one_epoch: train for one epoch")
    print("  - evaluate: evaluate the model")
    print("  - train_model: complete training pipeline")
