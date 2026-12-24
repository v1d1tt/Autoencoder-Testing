import struct

import numpy as np
import pytest
import torch

from letters.data import read_idx, split_indices, upright
from letters.evaluate import PCA, frechet, linear_probe, mse_per_image, psnr, quantise
from letters.models import VAE, VQVAE, Autoencoder, SkipAutoencoder
from letters.train import fit

torch.set_num_threads(1)  # the test workers already use every core


def fake_images(n=512):
    """Bright squares at random places: easy to learn, fast to make."""
    rng = np.random.default_rng(0)
    out = np.zeros((n, 28, 28), np.uint8)
    for img, (r, c) in zip(out, rng.integers(2, 18, (n, 2)), strict=True):
        img[r : r + 8, c : c + 8] = 255
    return torch.from_numpy(out)


def test_read_idx():
    raw = struct.pack(">HBBII", 0, 8, 2, 2, 3) + bytes(range(6))
    assert read_idx(raw).tolist() == [[0, 1, 2], [3, 4, 5]]
    with pytest.raises(ValueError):
        read_idx(b"\x00\x01" + raw[2:])


def test_upright_does_not_mirror():
    # An L: a tall stroke on the LEFT and a foot along the bottom.
    letter = np.zeros((28, 28), np.uint8)
    letter[4:24, 6] = 255
    letter[23, 6:18] = 255
    stored = letter.T[None]  # how EMNIST keeps it
    assert (upright(stored)[0] == letter).all()


def test_split_is_fixed_and_has_no_overlap():
    a, b = split_indices(1000)
    assert len(b) == 150 and sorted(torch.cat([a, b]).tolist()) == list(range(1000))
    assert (split_indices(1000)[0] == a).all()


MODELS = {
    "ann": lambda: Autoencoder("ann", 8),
    "cnn": lambda: Autoencoder("cnn", 8),
    "rescnn": lambda: Autoencoder("rescnn", 8),
    "skip": lambda: SkipAutoencoder(8),
    "vae": lambda: VAE(8, beta=0.1),
    "vqvae": lambda: VQVAE(16),
}


@pytest.mark.parametrize("name", MODELS)
def test_model_learns_and_keeps_shape(name):
    torch.manual_seed(0)
    model, images = MODELS[name](), fake_images(2048)
    history = fit(model, images, images[:128], seed=0, epochs=6)
    assert model(torch.rand(3, 1, 28, 28)).shape == (3, 1, 28, 28)
    assert history[-1]["val"] < 0.7 * history[0]["val"]


def test_bottleneck_is_the_only_path():
    """A plain autoencoder must redraw from the code alone; the skip model must not claim to."""
    x = torch.rand(4, 1, 28, 28)
    plain = Autoencoder("cnn", 8).eval()
    assert torch.equal(plain(x), plain.decode(plain.encode(x)))
    assert plain.encode(x).shape == (4, 8)
    assert MODELS["vqvae"]().eval().encode(x).shape == (4, 49)


def test_vae_kl_is_zero_only_for_the_prior():
    m = VAE(8, 1.0).eval()
    x = torch.rand(4, 1, 28, 28)
    assert (m.kl(x) >= 0).all()
    last = m.encoder[-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    assert m.kl(x).abs().max() == 0


def test_psnr_and_mse():
    a, b = torch.zeros(1, 1, 28, 28), torch.full((1, 1, 28, 28), 0.1)
    assert psnr(mse_per_image(a, b)).item() == pytest.approx(20, abs=1e-3)


def test_pca_is_exact_at_full_rank_and_improves_with_size():
    images = torch.from_numpy(np.random.default_rng(0).integers(0, 256, (900, 28, 28), np.uint8))
    x = images.unsqueeze(1).float() / 255
    pca = PCA(images)

    def err(z):
        enc, dec = pca.model(z, "cpu")
        return mse_per_image(dec(enc(x)), x).mean().item()

    assert err(784) < 1e-9 < err(64) < err(8)


def test_linear_probe_separates_easy_classes_and_not_noise():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 26, (2000,), generator=g)
    noise = torch.randn(2000, 26, generator=g)
    good = torch.eye(26)[y] * 6 + noise
    assert linear_probe(good[:1500], y[:1500], good[1500:], y[1500:]) > 0.95
    assert linear_probe(noise[:1500], y[:1500], noise[1500:], y[1500:]) < 0.15


def test_quantise():
    z = torch.linspace(-1, 1, 101)[:, None]
    low, high = z.min(0).values, z.max(0).values
    assert len(quantise(z, low, high, 2).unique()) == 4
    assert (quantise(z, low, high, 8) - z).abs().max() <= 1 / 255 + 1e-6


def test_frechet():
    g = torch.Generator().manual_seed(0)
    a = torch.randn(5000, 4, generator=g)
    assert abs(frechet(a, a)) < 1e-6
    assert frechet(a, a + 2) == pytest.approx(16, rel=1e-3)
