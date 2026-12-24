"""Random small models and their PyTorch answers. nn.test.ts must get the same answers.

uv run python web/tests/make_fixtures.py
"""

import json
from pathlib import Path

import torch

from letters.evaluate import PCA
from letters.export import export_model, export_pca
from letters.models import Autoencoder, SkipAutoencoder

here = Path(__file__).parent / "fixtures"
torch.manual_seed(0)
x = torch.rand(1, 1, 28, 28)
expected = {"x": x.flatten().tolist()}


def warm(model):
    """A few training passes, so that batch norm has statistics to fold in."""
    for _ in range(3):
        model.train()(torch.rand(16, 1, 28, 28))
    return model.eval()


with torch.no_grad():
    for kind in ("cnn", "rescnn"):
        m = warm(Autoencoder(kind, 4))
        expected[kind] = {"z": m.encode(x)[0].tolist(), "y": m(x).flatten().tolist()}
        export_model(m, here, kind)
    m = warm(SkipAutoencoder(4))
    expected["skip"] = {"z": m.encode(x)[0].tolist(), "y": m(x).flatten().tolist()}
    export_model(m, here, "skip")
    # The ANN has a million weights, so its layer types are covered by a small stand-in.
    s = torch.nn.Sequential(
        torch.nn.Flatten(), torch.nn.Linear(784, 6), torch.nn.BatchNorm1d(6), torch.nn.ReLU(),
        torch.nn.Linear(6, 4),
    )  # fmt: skip
    d = torch.nn.Sequential(torch.nn.Linear(4, 784), torch.nn.Sigmoid())
    ann = torch.nn.Module()
    ann.encoder, ann.decoder = s, d
    for _ in range(3):
        s.train()(torch.rand(16, 1, 28, 28))
    s.eval()
    expected["ann"] = {"z": s(x)[0].tolist(), "y": d(s(x)).flatten().tolist()}
    export_model(ann, here, "ann")
    pca = PCA((torch.rand(900, 28, 28) * 255).byte())
    enc, dec = pca.model(4, "cpu")
    expected["pca"] = {"z": enc(x)[0].tolist(), "y": dec(enc(x)).flatten().tolist()}
    export_pca(pca, 4, here)
    (here / "expected.json").write_text(json.dumps(expected))
