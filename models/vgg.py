"""
VGG16 (Simonyan & Zisserman, 2014)

Layer names and indices mirror torchvision.models.vgg16 so that
ImageNet-pretrained weights can be loaded without key remapping.
"""
import torch
import torch.nn as nn


class VGG16(nn.Module):
    """
    VGG16 architecture
    Input: 224x224 RGB image

    Architecture:
    - features: 13 convolutional layers (3x3 kernels) in 5 blocks
    - classifier: 3 fully connected layers with Dropout
    - ~134M parameters with a 10-class head
    """
    def __init__(self, num_classes=10):
        super(VGG16, self).__init__()

        # Layer names/indices mirror torchvision for weight compatibility
        self.features = nn.Sequential(
            # Block 1: 64 channels
            nn.Conv2d(3, 64, kernel_size=3, padding=1),   # 0
            nn.ReLU(inplace=False),                        # 1  # Use inplace=False for Grad-CAM compatibility
            nn.Conv2d(64, 64, kernel_size=3, padding=1),   # 2
            nn.ReLU(inplace=False),                        # 3
            nn.MaxPool2d(kernel_size=2, stride=2),         # 4

            # Block 2: 128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # 5
            nn.ReLU(inplace=False),                        # 6
            nn.Conv2d(128, 128, kernel_size=3, padding=1), # 7
            nn.ReLU(inplace=False),                        # 8
            nn.MaxPool2d(kernel_size=2, stride=2),         # 9

            # Block 3: 256 channels
            nn.Conv2d(128, 256, kernel_size=3, padding=1), # 10
            nn.ReLU(inplace=False),                        # 11
            nn.Conv2d(256, 256, kernel_size=3, padding=1), # 12
            nn.ReLU(inplace=False),                        # 13
            nn.Conv2d(256, 256, kernel_size=3, padding=1), # 14
            nn.ReLU(inplace=False),                        # 15
            nn.MaxPool2d(kernel_size=2, stride=2),         # 16

            # Block 4: 512 channels
            nn.Conv2d(256, 512, kernel_size=3, padding=1), # 17
            nn.ReLU(inplace=False),                        # 18
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # 19
            nn.ReLU(inplace=False),                        # 20
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # 21
            nn.ReLU(inplace=False),                        # 22
            nn.MaxPool2d(kernel_size=2, stride=2),         # 23

            # Block 5: 512 channels
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # 24
            nn.ReLU(inplace=False),                        # 25
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # 26
            nn.ReLU(inplace=False),                        # 27
            nn.Conv2d(512, 512, kernel_size=3, padding=1), # 28 - last convolutional layer
            nn.ReLU(inplace=False),                        # 29
            nn.MaxPool2d(kernel_size=2, stride=2),         # 30
        )

        # Adaptive average pooling
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        # Classifier
        # Index 6 is the output layer (num_classes); it is not loaded from pretrained weights
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),  # 0
            nn.ReLU(inplace=False),        # 1
            nn.Dropout(),                  # 2
            nn.Linear(4096, 4096),         # 3
            nn.ReLU(inplace=False),        # 4
            nn.Dropout(),                  # 5
            nn.Linear(4096, num_classes),  # 6 - last fully connected layer
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def vgg16(num_classes=10, **kwargs):
    """Convenience function to construct a VGG16 model"""
    return VGG16(num_classes=num_classes, **kwargs)


if __name__ == '__main__':
    # Smoke test
    model = VGG16(num_classes=10)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Verify the layer indices of features (needed by Grad-CAM)
    print("\nLast 5 layers in features:")
    for idx in range(26, 31):
        print(f"  {idx}: {model.features[idx]}")
