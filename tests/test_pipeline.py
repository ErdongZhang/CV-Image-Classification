import numpy as np
import pytest
import torch
import torch.nn as nn
from PIL import Image

from monkeyclf import pipeline
from monkeyclf.pipeline import FILED, REVIEW, ScreeningModel, predict_folder

CPU = torch.device("cpu")


def head(weight):
    layer = nn.Linear(3, len(weight), bias=False)
    layer.weight.data = torch.tensor(weight, dtype=torch.float32)
    layer.bias = nn.Parameter(torch.zeros(len(weight)))
    return layer


@pytest.fixture
def model():
    # feature 0 -> species a, feature 1 -> species b, feature 2 -> unknown; the gate only reacts to negative feature 0
    return ScreeningModel(gate=head([[5, 0, 0], [-5, 0, 0]]), threshold=0.6,
                          classifier=head([[5, 0, 0], [0, 5, 0], [0, 0, 5]]), species=["a", "b"])


def test_photo_is_filed_only_if_gate_and_classifier_call_it_known(model):
    x = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 1, 0]], dtype=np.float32)
    d = model.decide(x, CPU)
    assert d["decision"].tolist() == [FILED, FILED, REVIEW, REVIEW]
    assert d["species"].tolist()[:2] == ["a", "b"] and d["species"].isna().tolist()[2:] == [True, True]
    assert d["reason"].tolist() == ["", "", "classifier: unknown species", "gate: unknown species"]


def test_saved_model_makes_the_same_decisions(model, tmp_path):
    model.save(tmp_path / "m.pt")
    x = np.random.default_rng(0).normal(size=(20, 3)).astype(np.float32)
    loaded = ScreeningModel.load(tmp_path / "m.pt", CPU)
    assert loaded.decide(x, CPU).equals(model.decide(x, CPU))


def test_predict_folder_sends_unreadable_files_to_review(model, tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    Image.new("RGB", (300, 400)).save(tmp_path / "ok.jpg")
    Image.new("RGBA", (400, 300)).save(tmp_path / "sub" / "ok.png")
    (tmp_path / "broken.jpg").write_bytes(b"not a photo")
    (tmp_path / "notes.txt").write_text("ignored")
    monkeypatch.setattr(pipeline, "compute_features",
                        lambda df, root, device: np.tile(np.array([1, 0, 0], np.float32), (len(df), 1)))
    r = predict_folder(model, tmp_path, CPU).set_index("photo")
    assert sorted(r.index) == ["broken.jpg", "ok.jpg", "sub/ok.png"]
    assert r.loc["broken.jpg", ["decision", "reason"]].tolist() == [REVIEW, "file cannot be read"]
    assert r.loc[["ok.jpg", "sub/ok.png"], "species"].tolist() == ["a", "a"]
