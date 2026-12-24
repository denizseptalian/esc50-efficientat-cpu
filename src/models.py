"""Pembuat model: EfficientAT (mn04/mn10, pretrained AudioSet) atau CNN kecil dari nol."""
import contextlib
import io

from efficientat.mn.model import get_model as get_mobilenet
from src.cnn_small import SmallCNN

MODELS = {
    "mn04": dict(pretrained_name="mn04_as", width_mult=0.4),
    "mn10": dict(pretrained_name="mn10_as", width_mult=1.0),
}


def build_model(name, num_classes=50):
    if name == "cnn":
        return SmallCNN(num_classes=num_classes)
    cfg = MODELS[name]
    # get_model mencetak pesan saat membuang lapisan 527 kelas AudioSet; disembunyikan agar log rapi
    with contextlib.redirect_stdout(io.StringIO()):
        return get_mobilenet(num_classes=num_classes, head_type="mlp", se_dims="c", **cfg)


def count_params(model):
    return sum(p.numel() for p in model.parameters())
