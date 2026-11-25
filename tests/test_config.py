import pytest

from monkeyclf.config import load_config


def test_yaml_and_overrides_are_applied(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text("name: demo\nmodel:\n  name: efficientnet_b0\ntrain:\n  lr: 1.0e-4\n")
    cfg = load_config(path, ["train.epochs=3", "data.train_fraction=0.25", "train.amp=false"])
    assert cfg.name == "demo" and cfg.model.name == "efficientnet_b0"
    assert cfg.train.lr == 1e-4 and cfg.train.epochs == 3 and cfg.train.amp is False
    assert cfg.data.train_fraction == 0.25
    assert cfg.run_dir.as_posix() == "runs/demo/seed0"


def test_integer_is_accepted_for_float_field():
    assert load_config(None, ["data.train_fraction=1"]).data.train_fraction == 1.0


@pytest.mark.parametrize("override", ["train.epoch=3", "nonsense=1", "train=3"])
def test_unknown_or_invalid_keys_are_rejected(override):
    with pytest.raises(KeyError):
        load_config(None, [override])


def test_wrong_type_is_rejected():
    with pytest.raises(TypeError):
        load_config(None, ["train.epochs=many"])
