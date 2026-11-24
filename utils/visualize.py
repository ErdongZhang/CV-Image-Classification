"""
Visualization utilities
Responsibilities:
- Training history visualization
- Confusion matrix visualization
- Grad-CAM visualization
- Sample display
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from PIL import Image
import cv2
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MEAN, STD


# ========== Training history visualization ==========

def plot_training_history(history, save_path=None):
    """
    Plot training history curves

    Args:
        history: training history dict containing train_loss, train_acc, val_loss, val_acc, val_f1, lr
        save_path: save path
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    epochs = range(1, len(history['train_loss']) + 1)

    # Loss curves
    axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training and Validation Loss', fontsize=14)
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy curves
    axes[0, 1].plot(epochs, history['train_acc'], 'b-', label='Train Acc', linewidth=2)
    axes[0, 1].plot(epochs, history['val_acc'], 'r-', label='Val Acc', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy', fontsize=12)
    axes[0, 1].set_title('Training and Validation Accuracy', fontsize=14)
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)

    # F1-Score curve
    axes[1, 0].plot(epochs, history['val_f1'], 'g-', label='Val F1', linewidth=2)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('F1-Score', fontsize=12)
    axes[1, 0].set_title('Validation F1 Score', fontsize=14)
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)

    # Learning rate curve
    axes[1, 1].plot(epochs, history['lr'], 'm-', label='Learning Rate', linewidth=2)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Learning Rate', fontsize=12)
    axes[1, 1].set_title('Learning Rate Schedule', fontsize=14)
    axes[1, 1].set_yscale('log')
    axes[1, 1].legend(fontsize=10)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history curves saved to: {save_path}")

    plt.show()


# ========== Confusion matrix visualization ==========

def plot_confusion_matrix(cm, class_names, save_path=None, normalize=False):
    """
    Plot a confusion matrix

    Args:
        cm: confusion matrix
        class_names: list of class names
        save_path: save path
        normalize: whether to normalize
    """
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        title = 'Normalized Confusion Matrix'
        fmt = '.2f'
    else:
        title = 'Confusion Matrix (Raw Counts)'
        fmt = 'd'

    fig, ax = plt.subplots(figsize=(12, 10))

    # Draw a heatmap with seaborn
    sns.heatmap(
        cm, annot=True, fmt=fmt, cmap='Blues',
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, cbar_kws={'label': 'Number of samples' if not normalize else 'Proportion'}
    )

    ax.set_xlabel('Predicted class', fontsize=12)
    ax.set_ylabel('True class', fontsize=12)
    ax.set_title(title, fontsize=14)

    # Rotate x-axis labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    plt.setp(ax.get_yticklabels(), rotation=0)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusion matrix saved to: {save_path}")

    plt.show()


# ========== Sample visualization ==========

def plot_sample_images(dataloader, class_names, num_samples=8, save_path=None):
    """
    Display sample images

    Args:
        dataloader: data loader
        class_names: list of class names
        num_samples: number of samples to display
        save_path: save path
    """
    # Get one batch
    images, labels = next(iter(dataloader))

    # Limit the number displayed
    num_samples = min(num_samples, len(images))

    fig, axes = plt.subplots(2, num_samples // 2, figsize=(3 * num_samples // 2, 6))
    axes = axes.flatten()

    for i in range(num_samples):
        img = images[i].clone()

        # De-normalize
        for t, m, s in zip(img, MEAN, STD):
            t.mul_(s).add_(m)

        # Convert to numpy and reorder channels
        img_np = img.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)

        axes[i].imshow(img_np)
        axes[i].set_title(class_names[labels[i]], fontsize=10)
        axes[i].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Sample images saved to: {save_path}")

    plt.show()


def plot_class_distribution(class_counts, class_names, save_path=None):
    """
    Plot the class distribution

    Args:
        class_counts: number of samples per class
        class_names: list of class names
        save_path: save path
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    colors = plt.cm.tab10(np.linspace(0, 1, len(class_counts)))

    # Bar chart
    axes[0].bar(range(len(class_counts)), class_counts, color=colors)
    axes[0].set_xlabel('Class', fontsize=12)
    axes[0].set_ylabel('Number of samples', fontsize=12)
    axes[0].set_title('Class Distribution (Bar Chart)', fontsize=14)
    axes[0].set_xticks(range(len(class_counts)))
    axes[0].set_xticklabels(class_names, rotation=45, ha='right')

    for i, count in enumerate(class_counts):
        axes[0].text(i, count + 1, str(count), ha='center', va='bottom', fontsize=10)

    # Pie chart
    axes[1].pie(class_counts, labels=class_names, autopct='%1.1f%%',
                colors=colors, startangle=90)
    axes[1].set_title('Class Distribution (Pie Chart)', fontsize=14)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Class distribution chart saved to: {save_path}")

    plt.show()


# ========== Grad-CAM implementation ==========

class GradCAM:
    """
    Gradient-weighted Class Activation Mapping (Grad-CAM)

    Dependency-free implementation based on forward/backward hooks
    (Selvaraju et al., 2017).

    Algorithm:
    1. Forward pass: capture the feature maps (activations) of the target layer
    2. Backward pass: capture the gradients of the target layer
    3. Apply global average pooling to the gradients to get weights
    4. Weighted sum of the feature maps, followed by ReLU
    5. Upsample to the input size
    """

    def __init__(self, model, target_layer):
        """
        Initialize Grad-CAM

        Args:
            model: model
            target_layer: target convolutional layer (to visualize)
        """
        self.model = model
        self.target_layer = target_layer

        # Storage for feature maps and gradients
        self.activations = None
        self.gradients = None

        # Register hooks
        self.forward_hook = target_layer.register_forward_hook(self._save_activation)
        self.backward_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        """Save the feature maps from the forward pass"""
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        """Save the gradients from the backward pass"""
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        """
        Generate a Grad-CAM heatmap

        Args:
            input_tensor: input tensor (1, 3, H, W)
            class_idx: target class index; if None, the predicted class is used

        Returns:
            cam: heatmap in range [0, 1], same size as the input
        """
        # Make sure the model is in evaluation mode
        self.model.eval()

        # Forward pass
        output = self.model(input_tensor)

        # If no class is specified, use the predicted class
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward(retain_graph=True)

        # Get feature maps and gradients
        activations = self.activations[0]  # (C, H', W')
        gradients = self.gradients[0]      # (C, H', W')

        # Compute weights: global average pooling
        weights = gradients.mean(dim=[1, 2])  # (C,)

        # Weighted sum
        cam = (weights.view(-1, 1, 1) * activations).sum(dim=0)  # (H', W')

        # ReLU activation
        cam = torch.relu(cam)

        # Normalize to [0, 1]
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)

        # Convert to numpy
        cam = cam.cpu().numpy()

        # Upsample to the input size
        input_size = input_tensor.shape[2:]  # (H, W)
        cam = cv2.resize(cam, input_size[::-1])

        return cam

    def remove_hooks(self):
        """Remove the hooks and free memory"""
        self.forward_hook.remove()
        self.backward_hook.remove()


def visualize_gradcam(model, image_tensor, class_idx, class_names,
                      target_layer=None, save_path=None):
    """
    Visualize Grad-CAM

    Args:
        model: model
        image_tensor: input image tensor (1, 3, H, W)
        class_idx: ground-truth class index
        class_names: list of class names
        target_layer: target layer (selected automatically if None)
        save_path: save path
    """
    # Automatically select the target layer
    if target_layer is None:
        target_layer = auto_select_target_layer(model)

    # Create Grad-CAM
    grad_cam = GradCAM(model, target_layer)

    # Generate the heatmap
    cam = grad_cam(image_tensor)

    # Get the prediction
    with torch.no_grad():
        output = model(image_tensor)
        pred_idx = output.argmax(dim=1).item()

    # Prepare the original image
    img = image_tensor[0].clone().cpu()
    for t, m, s in zip(img, MEAN, STD):
        t.mul_(s).add_(m)
    img_np = img.permute(1, 2, 0).numpy()
    img_np = np.clip(img_np, 0, 1)

    # Create the heatmap overlay
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    overlay = 0.5 * img_np + 0.5 * heatmap
    overlay = np.clip(overlay, 0, 1)

    # Visualize
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img_np)
    axes[0].set_title('Original image', fontsize=12)
    axes[0].axis('off')

    axes[1].imshow(cam, cmap='jet')
    axes[1].set_title('Grad-CAM heatmap', fontsize=12)
    axes[1].axis('off')

    axes[2].imshow(overlay)
    axes[2].set_title(f'Overlay\nTrue: {class_names[class_idx]}\nPred: {class_names[pred_idx]}',
                      fontsize=12)
    axes[2].axis('off')

    plt.tight_layout()

    # Remove hooks
    grad_cam.remove_hooks()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Grad-CAM visualization saved to: {save_path}")

    plt.show()


def auto_select_target_layer(model):
    """
    Automatically select the target layer

    Target layer selection strategy per model:
    - ResNet: the last residual block of layer4
    - VGG/AlexNet: the last convolutional layer in features (not ReLU)
    - CNN (`SimpleCNN`): the last convolutional layer in features
    """
    model_name = model.__class__.__name__

    if 'ResNet' in model_name:
        # ResNet: the last residual block of layer4
        return model.layer4[-1]

    elif 'VGG' in model_name or 'AlexNet' in model_name:
        # VGG/AlexNet: the third-to-last layer in features (the last Conv)
        # features structure: [..., Conv, ReLU, MaxPool]
        return model.features[-3]

    elif 'SimpleCNN' in model_name:
        # CNN: find the last Conv layer
        for layer in reversed(model.features):
            if isinstance(layer, nn.Conv2d):
                return layer

    else:
        raise ValueError(f"Unsupported model type: {model_name}")


def plot_gradcam_comparison(model, dataloader, class_names, num_samples=4,
                            target_layer=None, save_path=None):
    """
    Batch visualization of Grad-CAM comparisons

    Args:
        model: model
        dataloader: data loader
        class_names: list of class names
        num_samples: number of samples
        target_layer: target layer
        save_path: save path
    """
    model.eval()

    # Automatically select the target layer
    if target_layer is None:
        target_layer = auto_select_target_layer(model)

    # Get samples
    images, labels = next(iter(dataloader))
    images = images[:num_samples]
    labels = labels[:num_samples]

    # Create Grad-CAM
    grad_cam = GradCAM(model, target_layer)

    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for i in range(num_samples):
        img_tensor = images[i:i+1]

        # Generate Grad-CAM
        cam = grad_cam(img_tensor)

        # Predict
        with torch.no_grad():
            output = model(img_tensor)
            pred_idx = output.argmax(dim=1).item()

        # Prepare the original image
        img = img_tensor[0].clone().cpu()
        for t, m, s in zip(img, MEAN, STD):
            t.mul_(s).add_(m)
        img_np = img.permute(1, 2, 0).numpy()
        img_np = np.clip(img_np, 0, 1)

        # Overlay
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
        overlay = 0.5 * img_np + 0.5 * heatmap
        overlay = np.clip(overlay, 0, 1)

        # Plot
        axes[i, 0].imshow(img_np)
        axes[i, 0].set_title(f'Original - {class_names[labels[i]]}', fontsize=10)
        axes[i, 0].axis('off')

        axes[i, 1].imshow(cam, cmap='jet')
        axes[i, 1].set_title('Grad-CAM', fontsize=10)
        axes[i, 1].axis('off')

        correct = '✓' if pred_idx == labels[i].item() else '✗'
        axes[i, 2].imshow(overlay)
        axes[i, 2].set_title(f'Overlay - Pred: {class_names[pred_idx]} {correct}', fontsize=10)
        axes[i, 2].axis('off')

    plt.tight_layout()

    # Remove hooks
    grad_cam.remove_hooks()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Grad-CAM comparison saved to: {save_path}")

    plt.show()


if __name__ == '__main__':
    print("Visualization utilities module")
    print("Main features:")
    print("  - plot_training_history: training history curves")
    print("  - plot_confusion_matrix: confusion matrix")
    print("  - plot_sample_images: sample display")
    print("  - GradCAM: Grad-CAM visualization class")
    print("  - visualize_gradcam: Grad-CAM for a single image")
    print("  - plot_gradcam_comparison: batch Grad-CAM comparison")
