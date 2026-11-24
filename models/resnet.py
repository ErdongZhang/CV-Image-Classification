"""
ResNet18 (He et al., 2015)

Layer names mirror torchvision.models.resnet18 so that
ImageNet-pretrained weights can be loaded without key remapping.
"""
import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """
    ResNet basic residual block
    Structure: conv3x3 -> BN -> ReLU -> conv3x3 -> BN -> + identity
    """
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()

        # Layer names mirror torchvision for weight compatibility
        self.conv1 = nn.Conv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=False)  # Use inplace=False for Grad-CAM compatibility

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # If dimensions don't match, downsample the identity
        if self.downsample is not None:
            identity = self.downsample(x)

        # Residual connection: F(x) + x
        out += identity
        out = self.relu(out)

        return out


class ResNet18(nn.Module):
    """
    ResNet18 architecture
    Input: 224x224 RGB image

    Architecture:
    - Stem: 7x7 convolution + max pooling
    - 4 residual stages (layer1-layer4), 2 BasicBlocks each
    - Global average pooling + linear classifier
    """
    def __init__(self, num_classes=10):
        super(ResNet18, self).__init__()

        self.in_channels = 64

        # Layer names mirror torchvision for weight compatibility

        # Stem: 7x7 convolution + max pooling
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=False)  # Use inplace=False for Grad-CAM compatibility
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Residual stages
        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)

        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, out_channels, num_blocks, stride):
        """
        Build a residual stage

        Args:
            block: BasicBlock type
            out_channels: number of output channels
            num_blocks: number of residual blocks in this stage
            stride: stride of the first block
        """
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            # When dimensions don't match, use a 1x1 convolution to adjust them
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.in_channels, out_channels * block.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion

        for _ in range(1, num_blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Residual stages
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Classification head
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x


def resnet18(num_classes=10, **kwargs):
    """Convenience function to construct a ResNet18 model"""
    return ResNet18(num_classes=num_classes, **kwargs)


if __name__ == '__main__':
    # Smoke test
    model = ResNet18(num_classes=10)
    x = torch.randn(2, 3, 224, 224)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Print layer names (to verify pretrained weight loading)
    print("\nLayer names:")
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.BatchNorm2d, nn.Linear)):
            print(f"  {name}")
