import pytest
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from monkeyclf.models import (
    apply_finetune,
    build_model,
    feature_extractor,
    freeze_norm_statistics,
    gradcam_reshape_transform,
    gradcam_target_layer,
    head_module,
)

ARCHS = ["efficientnet_b0", "convnext_tiny", "dinov2_vits14"]


def model(name, image_size=224):
    return build_model(name, num_classes=10, pretrained=False, image_size=image_size)


@pytest.mark.parametrize("name", ARCHS)
def test_models_output_one_logit_per_class(name):
    assert model(name).eval()(torch.randn(2, 3, 224, 224)).shape == (2, 10)


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError):
        build_model("alexnet", 10)


@pytest.mark.parametrize("name", ARCHS)
def test_head_strategy_trains_only_the_classifier(name):
    m = apply_finetune(model(name), "head")
    trainable = [p for p in m.parameters() if p.requires_grad]
    assert trainable and {id(p) for p in trainable} == {id(p) for p in head_module(m).parameters()}


@pytest.mark.parametrize("name", ["efficientnet_b0", "convnext_tiny"])
def test_partial_cnn_freezes_first_half_of_features(name):
    m = apply_finetune(model(name), "partial")
    half = len(m.features) // 2
    assert not any(p.requires_grad for p in m.features[:half].parameters())
    assert all(p.requires_grad for p in m.features[half:].parameters())
    assert all(p.requires_grad for p in head_module(m).parameters())


def test_partial_vit_freezes_embeddings_and_first_half_of_blocks():
    m = apply_finetune(model("dinov2_vits14"), "partial")
    half = len(m.blocks) // 2
    assert not m.cls_token.requires_grad and not m.pos_embed.requires_grad
    assert not any(p.requires_grad for p in m.patch_embed.parameters())
    assert not any(p.requires_grad for p in m.blocks[:half].parameters())
    assert all(p.requires_grad for p in m.blocks[half:].parameters())


def test_full_strategy_trains_everything():
    m = apply_finetune(apply_finetune(model("convnext_tiny"), "head"), "full")
    assert all(p.requires_grad for p in m.parameters())


def test_frozen_batchnorm_keeps_running_statistics():
    m = apply_finetune(model("efficientnet_b0"), "partial")
    m.train()
    freeze_norm_statistics(m)
    frozen_bn, trainable_bn = m.features[0][1], m.features[-1][1]
    before = frozen_bn.running_mean.clone()
    m(torch.randn(4, 3, 64, 64))
    assert not frozen_bn.training and torch.equal(before, frozen_bn.running_mean)
    assert trainable_bn.training


@pytest.mark.parametrize("name", ARCHS)
def test_feature_extractor_plus_head_equals_full_model(name):
    m = model(name).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        expected = m(x)
        backbone, head = feature_extractor(m)
        assert torch.allclose(head(backbone(x)), expected, atol=1e-5)


@pytest.mark.parametrize("name", ARCHS)
def test_gradcam_works_even_with_a_frozen_backbone(name):
    m = apply_finetune(model(name), "head").eval()
    with GradCAM(model=m, target_layers=[gradcam_target_layer(m)],
                 reshape_transform=gradcam_reshape_transform(m)) as cam:
        cam.compute_input_gradient = True  # needed when the backbone is frozen
        heatmap = cam(input_tensor=torch.randn(1, 3, 224, 224), targets=[ClassifierOutputTarget(0)])
    assert heatmap.shape == (1, 224, 224)
