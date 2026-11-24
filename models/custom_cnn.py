"""
CNN - convolutional baseline trained from scratch (class `SimpleCNN`)
"""
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """
    Five convolutional blocks (Conv -> ReLU -> MaxPool) followed by a
    three-layer fully connected head. Expects 224x224 RGB input.
    """
    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        # Feature extractor
        self.features = nn.Sequential(
            # Block 1: 3 -> 32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),  # Use inplace=False for Grad-CAM compatibility
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 2: 32 -> 64
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 3: 64 -> 128
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 4: 128 -> 256
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Block 5: 256 -> 512
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Classification head
        # 224x224 input -> 7x7 feature map after five 2x downsampling stages
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=False),
            nn.Dropout(0.5),
            nn.Linear(4096, 1024),
            nn.ReLU(inplace=False),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


def simple_cnn(num_classes=10, **kwargs):
    """Convenience function to construct a CNN model"""
    return SimpleCNN(num_classes=num_classes, **kwargs)


if __name__ == '__main__':
    # Smoke test
    model = SimpleCNN(num_classes=10)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
