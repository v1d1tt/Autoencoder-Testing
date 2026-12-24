"""Scores. All of them run on images that the models never trained on."""

import torch
import torch.nn.functional as F

from .train import batches


@torch.no_grad()
def apply(fn, images: torch.Tensor) -> torch.Tensor:
    return torch.cat([fn(x) for x in batches(images)])


def mse_per_image(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a - b) ** 2).flatten(1).mean(1)


def psnr(mse: torch.Tensor) -> torch.Tensor:
    """Decibels, for images in [0, 1]."""
    return -10 * torch.log10(mse.clamp_min(1e-10))


class PCA:
    """The best possible linear autoencoder. The baseline that every network must beat."""

    def __init__(self, images: torch.Tensor):
        # float64 on the CPU: MPS has no float64.
        x = images.cpu().flatten(1).double() / 255
        self.mean = x.mean(0)
        x = x - self.mean
        _, vectors = torch.linalg.eigh(x.T @ x / len(x))
        self.axes = vectors.flip(1)  # largest variance first

    def model(self, z: int, dev) -> tuple:
        mean, w = self.mean.float().to(dev), self.axes[:, :z].float().to(dev)

        def encode(x):
            return (x.flatten(1) - mean) @ w

        def decode(c):
            return (c @ w.T + mean).view(-1, 1, 28, 28).clamp(0, 1)

        return encode, decode


def linear_probe(train_z, train_y, test_z, test_y, steps: int = 100) -> float:
    """Accuracy of a plain linear classifier that sees only the codes."""
    mean, std = train_z.mean(0), train_z.std(0) + 1e-6
    a, b = (train_z - mean) / std, (test_z - mean) / std
    w = torch.zeros(a.shape[1], 26, device=a.device, requires_grad=True)
    c = torch.zeros(26, device=a.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, c], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(a @ w + c, train_y) + 1e-4 * (w**2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return ((b @ w + c).argmax(1) == test_y).float().mean().item()


def quantise(z: torch.Tensor, low, high, bits: int) -> torch.Tensor:
    """Round each code number to one of 2**bits levels between low and high."""
    levels = 2**bits - 1
    unit = ((z - low) / (high - low).clamp_min(1e-8)).clamp(0, 1)
    return (unit * levels).round() / levels * (high - low) + low


def frechet(a: torch.Tensor, b: torch.Tensor) -> float:
    """Distance between two sets of features (the FID formula). Lower is closer."""
    a, b = a.cpu().double(), b.cpu().double()
    ma, mb, ca, cb = a.mean(0), b.mean(0), torch.cov(a.T), torch.cov(b.T)
    # trace(sqrt(ca @ cb)), computed through a symmetric matrix so that eigh works.
    va, ua = torch.linalg.eigh(ca)
    root = ua @ torch.diag(va.clamp_min(0).sqrt()) @ ua.T
    cross = torch.linalg.eigvalsh(root @ cb @ root).clamp_min(0).sqrt().sum()
    return ((ma - mb) ** 2).sum().add(ca.trace() + cb.trace() - 2 * cross).item()
