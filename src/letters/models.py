"""The models. Every one maps (B, 1, 28, 28) images in [0, 1] to the same shape."""

import torch
import torch.nn.functional as F
from torch import nn


def conv(cin: int, cout: int) -> nn.Sequential:
    """Halve the height and width."""
    return nn.Sequential(nn.Conv2d(cin, cout, 3, 2, 1), nn.BatchNorm2d(cout), nn.ReLU())


def deconv(cin: int, cout: int) -> nn.Sequential:
    """Double the height and width."""
    return nn.Sequential(nn.ConvTranspose2d(cin, cout, 4, 2, 1), nn.BatchNorm2d(cout), nn.ReLU())


class Residual(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1), nn.BatchNorm2d(c), nn.ReLU(),
            nn.Conv2d(c, c, 3, 1, 1), nn.BatchNorm2d(c),
        )  # fmt: skip

    def forward(self, x):
        return F.relu(x + self.body(x))


def backbone(kind: str, z_in: int, z_out: int) -> tuple[nn.Module, nn.Module]:
    """Build an encoder that ends in z_out numbers and a decoder that starts from z_in."""
    if kind == "ann":
        enc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, z_out),
        )  # fmt: skip
        dec = nn.Sequential(
            nn.Linear(z_in, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Linear(512, 784), nn.Unflatten(1, (1, 28, 28)), nn.Sigmoid(),
        )  # fmt: skip
        return enc, dec

    if kind not in ("cnn", "rescnn"):
        raise ValueError(f"unknown backbone {kind!r}")
    a, b = (16, 32)
    extra = (lambda c: [Residual(c)]) if kind == "rescnn" else (lambda c: [])
    enc = nn.Sequential(
        conv(1, a), *extra(a), conv(a, b), *extra(b), nn.Flatten(), nn.Linear(b * 49, z_out)
    )
    dec = nn.Sequential(
        nn.Linear(z_in, b * 49), nn.ReLU(), nn.Unflatten(1, (b, 7, 7)),
        *extra(b), deconv(b, a), *extra(a),
        nn.ConvTranspose2d(a, 1, 4, 2, 1), nn.Sigmoid(),
    )  # fmt: skip
    return enc, dec


class Autoencoder(nn.Module):
    def __init__(self, kind: str, z: int):
        super().__init__()
        self.encoder, self.decoder = backbone(kind, z, z)

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))

    def loss(self, x):
        return F.mse_loss(self(x), x)


class VAE(nn.Module):
    """The encoder gives a mean and a spread; the KL term pulls codes towards N(0, 1)."""

    def __init__(self, z: int, beta: float):
        super().__init__()
        self.encoder, self.decoder = backbone("cnn", z, 2 * z)
        self.beta = beta

    def encode(self, x):
        return self.encoder(x).chunk(2, dim=1)[0]

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))

    def kl(self, x):
        """KL divergence per latent dimension, in nats, shape (B, z)."""
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        return 0.5 * (mu**2 + logvar.exp() - 1 - logvar)

    def loss(self, x):
        mu, logvar = self.encoder(x).chunk(2, dim=1)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        kl = 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(1).mean()
        # Dividing by 784 keeps the reconstruction term equal to the plain MSE.
        return F.mse_loss(self.decode(z), x) + self.beta * kl / 784


class SkipAutoencoder(nn.Module):
    """U-Net style: the decoder also gets the encoder's feature maps directly."""

    def __init__(self, z: int):
        super().__init__()
        self.enc1, self.enc2 = conv(1, 16), conv(16, 32)
        self.to_z = nn.Sequential(nn.Flatten(), nn.Linear(32 * 49, z))
        self.from_z = nn.Sequential(nn.Linear(z, 32 * 49), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)))
        self.dec1 = deconv(64, 16)
        self.dec2 = nn.Sequential(nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Sigmoid())

    def features(self, x):
        s1 = self.enc1(x)
        s2 = self.enc2(s1)
        return self.to_z(s2), s1, s2

    def encode(self, x):
        return self.features(x)[0]

    def decode(self, z, s1, s2):
        h = self.dec1(torch.cat([self.from_z(z), s2], 1))
        return self.dec2(torch.cat([h, s1], 1))

    def forward(self, x):
        return self.decode(*self.features(x))

    def loss(self, x):
        return F.mse_loss(self(x), x)


class VQVAE(nn.Module):
    """Store a letter as a 7x7 grid of entries from a learned codebook of k vectors."""

    def __init__(self, k: int, dim: int = 16, decay: float = 0.99, commitment: float = 0.25):
        super().__init__()
        self.k, self.dim, self.decay, self.commitment = k, dim, decay, commitment
        self.encoder = nn.Sequential(conv(1, 16), conv(16, 32), nn.Conv2d(32, dim, 1))
        self.decoder = nn.Sequential(
            nn.Conv2d(dim, 32, 3, 1, 1), nn.BatchNorm2d(32), nn.ReLU(),
            deconv(32, 16), nn.ConvTranspose2d(16, 1, 4, 2, 1), nn.Sigmoid(),
        )  # fmt: skip
        self.register_buffer("codebook", torch.randn(k, dim))
        self.register_buffer("counts", torch.ones(k))
        self.register_buffer("sums", self.codebook.clone())
        self.register_buffer("started", torch.tensor(False))

    def encode(self, x):
        """Codebook indices, shape (B, 49)."""
        return self._nearest(self._vectors(x)).view(-1, 49)

    def decode(self, idx):
        q = self.codebook[idx.reshape(-1)].view(-1, 7, 7, self.dim).permute(0, 3, 1, 2)
        return self.decoder(q)

    def forward(self, x):
        return self.decode(self.encode(x))

    def _vectors(self, x):
        return self.encoder(x).permute(0, 2, 3, 1).reshape(-1, self.dim)

    def _nearest(self, v):
        d = (v**2).sum(1, keepdim=True) - 2 * v @ self.codebook.T + (self.codebook**2).sum(1)
        return d.argmin(1)

    @torch.no_grad()
    def _update_codebook(self, v, idx):
        n = torch.zeros(self.k, device=v.device).index_add_(0, idx, torch.ones_like(v[:, 0]))
        s = torch.zeros_like(self.sums).index_add_(0, idx, v)
        self.counts.mul_(self.decay).add_(n, alpha=1 - self.decay)
        self.sums.mul_(self.decay).add_(s, alpha=1 - self.decay)
        # An entry that nothing uses moves to a random current vector.
        dead = (self.counts < 0.5)[:, None]
        fresh = v[torch.randint(len(v), (self.k,), device=v.device)]
        self.counts.copy_(torch.where(dead[:, 0], torch.ones_like(self.counts), self.counts))
        self.sums.copy_(torch.where(dead, fresh, self.sums))
        self.codebook.copy_(self.sums / self.counts[:, None])

    def loss(self, x):
        v = self._vectors(x)
        if self.training and not self.started:
            pick = torch.randint(len(v), (self.k,), device=v.device)
            self.codebook.copy_(v[pick].detach())
            self.sums.copy_(self.codebook)
            self.started.fill_(True)
        idx = self._nearest(v)
        q = self.codebook[idx]
        commit = F.mse_loss(v, q)
        # Straight-through: use q forwards, but give v the gradient.
        st = (v + (q - v).detach()).view(-1, 7, 7, self.dim).permute(0, 3, 1, 2)
        out = F.mse_loss(self.decoder(st), x) + self.commitment * commit
        if self.training:
            self._update_codebook(v.detach(), idx)
        return out


class Classifier(nn.Module):
    """An independent reader of letters. It judges the redrawn images."""

    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(
            conv(1, 32), Residual(32), conv(32, 64), Residual(64),
            nn.Flatten(), nn.Linear(64 * 49, 128), nn.ReLU(),
        )  # fmt: skip
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, 26))

    def features(self, x):
        return self.body(x)

    def forward(self, x):
        return self.head(self.body(x))
