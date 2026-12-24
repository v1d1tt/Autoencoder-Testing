"""EMNIST Letters: download, read, and turn the letters the right way round."""

import gzip
import hashlib
import struct
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

URL = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"
MD5 = "58c8d27c78d21e728a6bc7b3cc06412e"
VAL_FRACTION = 0.15
SPLIT_SEED = 18


@dataclass
class Letters:
    """Images are uint8, shape (N, 28, 28). Labels are 0 to 25 for A to Z."""

    train: torch.Tensor
    train_y: torch.Tensor
    val: torch.Tensor
    val_y: torch.Tensor
    test: torch.Tensor
    test_y: torch.Tensor


def read_idx(raw: bytes) -> np.ndarray:
    """Read the IDX format used by MNIST and EMNIST."""
    zero, dtype, ndim = struct.unpack(">HBB", raw[:4])
    if zero != 0 or dtype != 8:
        raise ValueError("not an unsigned-byte IDX file")
    shape = struct.unpack(f">{ndim}I", raw[4 : 4 + 4 * ndim])
    return np.frombuffer(raw, np.uint8, offset=4 + 4 * ndim).reshape(shape)


def upright(images: np.ndarray) -> np.ndarray:
    """EMNIST stores each image with rows and columns swapped. Swap them back.

    A transpose is the whole fix. An extra flip would mirror every letter.
    """
    return images.transpose(0, 2, 1).copy()


def split_indices(n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A fixed train and validation split, the same for every model and seed."""
    order = torch.randperm(n, generator=torch.Generator().manual_seed(SPLIT_SEED))
    n_val = int(n * VAL_FRACTION)
    return order[n_val:], order[:n_val]


def download(root: Path) -> Path:
    archive = root / "gzip.zip"
    if not archive.exists():
        root.mkdir(parents=True, exist_ok=True)
        partial = archive.with_suffix(".part")
        urllib.request.urlretrieve(URL, partial)
        partial.rename(archive)
    return archive


def _verify(archive: Path) -> None:
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "md5").hexdigest()
    if digest != MD5:
        raise ValueError(f"{archive} has the wrong checksum; delete it and run again")


def load(root: Path = Path("data")) -> Letters:
    cache = root / "letters.pt"
    if cache.exists():
        return Letters(**torch.load(cache, weights_only=True))

    archive = download(root)
    _verify(archive)
    arrays = {}
    with zipfile.ZipFile(archive) as z:
        for split in ("train", "test"):
            for kind in ("images-idx3", "labels-idx1"):
                name = f"gzip/emnist-letters-{split}-{kind}-ubyte.gz"
                arrays[split, kind[:6]] = read_idx(gzip.decompress(z.read(name)))

    x = torch.from_numpy(upright(arrays["train", "images"]))
    y = torch.from_numpy(arrays["train", "labels"].astype(np.int64)) - 1
    tr, va = split_indices(len(x))
    letters = Letters(
        train=x[tr],
        train_y=y[tr],
        val=x[va],
        val_y=y[va],
        test=torch.from_numpy(upright(arrays["test", "images"])),
        test_y=torch.from_numpy(arrays["test", "labels"].astype(np.int64)) - 1,
    )
    torch.save(vars(letters), cache)
    return letters
