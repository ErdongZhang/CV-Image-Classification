"""
Candidate models and fine-tuning strategies.

Each candidate represents one trade-off the business cares about:

=================  =======================  ==================================
name               trade-off                source
=================  =======================  ==================================
efficientnet_b0    deployment cost (edge)   torchvision, ImageNet-1k
convnext_tiny      accuracy ceiling         torchvision, ImageNet-1k
dinov2_vits14      labelling cost           timm, DINOv2 self-supervised
=================  =======================  ==================================

Fine-tuning strategies
----------------------
head     train only the new classification layer (backbone frozen)
partial  freeze the early half of the backbone's stages (stem and first
         stages: generic low-level features), train the rest + head.
         Early stages hold few parameters, so most weights are still
         trained (EfficientNet-B0 98%, ConvNeXt-Tiny 96%); runs record the
         exact share in metrics.json (params_trainable / params_total).
full     train everything
"""
from __future__ import annotations

from typing import Callable

import timm
import torch
import torch.nn as nn
import torchvision

TIMM_MODELS = {
    # short name -> timm model name
    "dinov2_vits14": "vit_small_patch14_dinov2.lvd142m",
}
TORCHVISION_MODELS = {"efficientnet_b0", "convnext_tiny"}


def build_model(name: str, num_classes: int, pretrained: bool = True, image_size: int = 224) -> nn.Module:
    if name in TIMM_MODELS:
        return timm.create_model(TIMM_MODELS[name], pretrained=pretrained, num_classes=num_classes,
                                 img_size=image_size)
    if name in TORCHVISION_MODELS:
        model = torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)
        last = model.classifier[-1]
        model.classifier[-1] = nn.Linear(last.in_features, num_classes)
        return model
    raise ValueError(f"Unknown model {name!r}; choose from {sorted(TIMM_MODELS) + sorted(TORCHVISION_MODELS)}")


def is_vit(model: nn.Module) -> bool:
    return hasattr(model, "blocks") and hasattr(model, "patch_embed")


def head_module(model: nn.Module) -> nn.Linear:
    if hasattr(model, "get_classifier"):     # timm
        return model.get_classifier()
    return model.classifier[-1]               # torchvision EfficientNet / ConvNeXt


def set_head(model: nn.Module, head: nn.Module) -> None:
    if hasattr(model, "get_classifier"):
        model.head = head
    else:
        model.classifier[-1] = head


def _backbone_first_half(model: nn.Module) -> list:
    if is_vit(model):
        blocks = list(model.blocks)
        return [model.patch_embed, *blocks[: len(blocks) // 2]]
    features = model.features
    return list(features[: len(features) // 2])


def apply_finetune(model: nn.Module, strategy: str) -> nn.Module:
    """Set `requires_grad` according to the fine-tuning strategy."""
    if strategy not in ("head", "partial", "full"):
        raise ValueError(f"Unknown fine-tuning strategy: {strategy!r} (use head, partial or full)")
    for p in model.parameters():
        p.requires_grad = strategy != "head"
    if strategy == "head":
        for p in head_module(model).parameters():
            p.requires_grad = True
    elif strategy == "partial":
        for module in _backbone_first_half(model):
            for p in module.parameters():
                p.requires_grad = False
        if is_vit(model):  # embeddings belong to the frozen early part
            for p in (model.cls_token, model.pos_embed):
                p.requires_grad = False
    return model


def freeze_norm_statistics(model: nn.Module) -> None:
    """
    Put BatchNorm layers whose parameters are frozen into eval mode.

    Call after `model.train()`. Otherwise frozen layers would still update their
    running mean/variance from the new data, silently changing the frozen
    backbone. (LayerNorm has no running statistics.)
    """
    for module in model.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            params = list(module.parameters())
            if params and not any(p.requires_grad for p in params):
                module.eval()


def feature_extractor(model: nn.Module) -> tuple[nn.Module, nn.Linear]:
    """Split into (backbone returning pooled features, linear head) for feature caching."""
    head = head_module(model)
    set_head(model, nn.Identity())
    return model, head


# ------------------------------------------------------------------ Grad-CAM
def gradcam_target_layer(model: nn.Module) -> nn.Module:
    """
    Layer whose activations Grad-CAM explains, for use with pytorch-grad-cam:

        GradCAM(model=model, target_layers=[gradcam_target_layer(model)],
                reshape_transform=gradcam_reshape_transform(model))
    """
    if is_vit(model):
        return model.blocks[-1].norm1
    return model.features[-1]


def gradcam_reshape_transform(model: nn.Module) -> Callable | None:
    """ViT outputs a token sequence; drop the CLS token and lay patches out on their grid."""
    if not is_vit(model):
        return None
    height, width = model.patch_embed.grid_size
    n_prefix = model.num_prefix_tokens

    def reshape(tokens: torch.Tensor) -> torch.Tensor:
        patches = tokens[:, n_prefix:, :]
        return patches.reshape(tokens.size(0), height, width, tokens.size(2)).permute(0, 3, 1, 2)

    return reshape


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
