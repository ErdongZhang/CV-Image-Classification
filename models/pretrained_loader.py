"""
Pretrained weight loading and fine-tuning utilities.

Transfers torchvision ImageNet weights into the project's model implementations
and applies layer-freezing strategies for fine-tuning.
"""
import torch
import torchvision.models as models


def load_pretrained_weights(model, model_name, verbose=True):
    """
    Load ImageNet-pretrained torchvision weights into a project model.

    Parameters are matched by key and copied only when shapes are identical.
    The classification head (num_classes != 1000) is therefore left at its
    initialized values.

    Args:
        model: model instance
        model_name: model name, supports 'resnet18', 'vgg16', 'alexnet'
        verbose: whether to print loading information

    Returns:
        The model with pretrained weights loaded
    """
    # 1. Get the official pretrained weights
    if model_name == 'resnet18':
        official_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    elif model_name == 'vgg16':
        official_model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    elif model_name == 'alexnet':
        official_model = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
    else:
        if verbose:
            print(f"⚠️  Model {model_name} does not support pretrained weight loading")
        return model

    # 2. Extract state_dicts
    official_sd = official_model.state_dict()
    our_sd = model.state_dict()

    # 3. Shape check, build the dictionary of loadable weights
    loadable = {}
    skipped = []

    for key in our_sd:
        if key in official_sd:
            # Shapes must match exactly
            if our_sd[key].shape == official_sd[key].shape:
                loadable[key] = official_sd[key]
            else:
                skipped.append((key, our_sd[key].shape, official_sd[key].shape))
        else:
            # Key not present in the torchvision model; keep the initialized value
            pass

    # 4. Inject weights
    our_sd.update(loadable)
    model.load_state_dict(our_sd)

    # 5. Print loading information
    if verbose:
        print(f"✅ Successfully loaded pretrained weights: {model_name}")
        print(f"   Loaded parameters: {len(loadable)}/{len(our_sd)}")
        if skipped:
            print(f"   Skipped parameters (shape mismatch, usually the classification head):")
            for key, our_shape, off_shape in skipped:
                print(f"     - {key}: our {our_shape} vs official {off_shape}")

    return model


def freeze_backbone(model, model_name, strategy='A'):
    """
    Freeze the parameters of the model backbone

    Strategies:
    - 'A': freeze the entire backbone, train only the classification head (for very little data)
    - 'B': freeze shallow features, unfreeze deep features (balances efficiency and performance)
    - 'C': unfreeze all parameters (for plenty of data)

    Args:
        model: model instance
        model_name: model name
        strategy: freezing strategy 'A', 'B', 'C'

    Returns:
        The model with the freezing strategy applied
    """
    if strategy == 'C':
        # Unfreeze all parameters, do nothing
        print("Strategy C: training with all parameters unfrozen")
        return model

    if model_name == 'resnet18':
        if strategy == 'A':
            # Freeze all layers except fc
            for name, param in model.named_parameters():
                if 'fc' not in name:
                    param.requires_grad = False
            print("Strategy A: freeze the entire backbone, train only the classification head")

        elif strategy == 'B':
            # Freeze conv1, bn1, layer1, layer2; unfreeze layer3, layer4, fc
            # Match by prefix: a substring match would also catch the conv1/bn1
            # inside every residual block (e.g. 'layer3.0.conv1.weight')
            frozen_prefixes = ('conv1.', 'bn1.', 'layer1.', 'layer2.')
            for name, param in model.named_parameters():
                param.requires_grad = not name.startswith(frozen_prefixes)
            print("Strategy B: freeze shallow layers (conv1, bn1, layer1, layer2), unfreeze deep layers (layer3, layer4, fc)")

    elif model_name in ['vgg16', 'alexnet']:
        if strategy == 'A':
            # Freeze features, train only the classifier
            for name, param in model.named_parameters():
                if 'classifier' not in name:
                    param.requires_grad = False
            print("Strategy A: freeze all features, train only the classifier")

        elif strategy == 'B':
            # VGG/AlexNet: freeze the early conv layers, unfreeze the rest + classifier.
            # idx counts parameter tensors (each conv has a weight and a bias), not layers:
            # VGG16: 26 tensors (13 convs), freezing 20 freezes the first 10 convs
            # AlexNet: 10 tensors (5 convs), freezing 8 freezes the first 4 convs
            if model_name == 'vgg16':
                freeze_until = 20
            else:  # alexnet
                freeze_until = 8

            for idx, (name, param) in enumerate(model.features.named_parameters()):
                param.requires_grad = idx >= freeze_until

            # Unfreeze the whole classifier
            for param in model.classifier.parameters():
                param.requires_grad = True

            print(f"Strategy B: freeze the first {freeze_until} feature layers, unfreeze the remaining layers and the classifier")

    # Count trainable parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")

    return model


def apply_finetune_strategy(model, model_name, strategy, verbose=True):
    """
    Convenience function to apply a fine-tuning strategy

    Args:
        model: model instance
        model_name: model name
        strategy: fine-tuning strategy 'A', 'B', 'C'
        verbose: whether to print information

    Returns:
        The model with the fine-tuning strategy applied
    """
    return freeze_backbone(model, model_name, strategy)


if __name__ == '__main__':
    # Test pretrained weight loading
    from resnet import ResNet18
    from vgg import VGG16
    from alexnet import AlexNet

    print("=" * 60)
    print("Testing ResNet18 pretrained weight loading")
    print("=" * 60)
    model = ResNet18(num_classes=10)
    model = load_pretrained_weights(model, 'resnet18')

    print("\n" + "=" * 60)
    print("Testing VGG16 pretrained weight loading")
    print("=" * 60)
    model = VGG16(num_classes=10)
    model = load_pretrained_weights(model, 'vgg16')

    print("\n" + "=" * 60)
    print("Testing AlexNet pretrained weight loading")
    print("=" * 60)
    model = AlexNet(num_classes=10)
    model = load_pretrained_weights(model, 'alexnet')

    print("\n" + "=" * 60)
    print("Testing freezing strategy B")
    print("=" * 60)
    model = ResNet18(num_classes=10)
    model = load_pretrained_weights(model, 'resnet18', verbose=False)
    model = freeze_backbone(model, 'resnet18', strategy='B')
