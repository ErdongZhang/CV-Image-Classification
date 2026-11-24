"""
AlexNet (Krizhevsky et al., 2012)

Layer names and indices mirror torchvision.models.alexnet so that
ImageNet-pretrained weights can be loaded without key remapping.
"""
import torch
import torch.nn as nn


class AlexNet(nn.Module):
    """
    AlexNet architecture
    Input: 224x224 RGB image

    Architecture:
    - features: 5 convolutional layers with ReLU and max pooling
    - classifier: 3 fully connected layers with Dropout
    """
    def __init__(self, num_classes=10):
        super(AlexNet, self).__init__()

        # Layer names/indices mirror torchvision for weight compatibility
        self.features = nn.Sequential(
            # Conv1: 3 -> 64, 11x11, stride=4, padding=2
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=False),  # Use inplace=False for Grad-CAM compatibility
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv2: 64 -> 192, 5x5, padding=2
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # Conv3: 192 -> 384, 3x3, padding=1
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),

            # Conv4: 384 -> 256, 3x3, padding=1
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),

            # Conv5: 256 -> 256, 3x3, padding=1
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        # Adaptive average pooling: resize feature maps to a fixed size
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        # Classifier
        # Index 6 is the output layer (num_classes); it is not loaded from pretrained weights
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=False),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=False),
            # index 6: the last fully connected layer, outputs num_classes
            nn.Linear(4096, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def alexnet(num_classes=10, **kwargs):
    """Convenience function to construct an AlexNet model"""
    return AlexNet(num_classes=num_classes, **kwargs)


if __name__ == '__main__':
    # Smoke test
    model = AlexNet(num_classes=10)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Print the layer indices of features (to verify naming)
    print("\nFeatures layers:")
    for idx, layer in enumerate(model.features):
        print(f"  {idx}: {layer}")
