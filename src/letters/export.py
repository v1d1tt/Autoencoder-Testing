"""Write trained models in a small format that the web page can read.

One .bin file holds all weights as float16. A JSON list says which layers use them.
Batch norm is folded into the layer before it, so the page needs only a few layer types.
"""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval, fuse_linear_bn_eval

from .models import Residual, SkipAutoencoder


def flat(module) -> list[nn.Module]:
    if isinstance(module, nn.Sequential):
        return [leaf for child in module for leaf in flat(child)]
    return [module]


def fused(module) -> list[nn.Module]:
    out: list[nn.Module] = []
    for layer in flat(module):
        if isinstance(layer, nn.BatchNorm2d):
            prev = out.pop()
            out.append(fuse_conv_bn_eval(prev, layer, isinstance(prev, nn.ConvTranspose2d)))
        elif isinstance(layer, nn.BatchNorm1d):
            out.append(fuse_linear_bn_eval(out.pop(), layer))
        else:
            out.append(layer)
    return out


class Writer:
    def __init__(self):
        self.chunks: list[torch.Tensor] = []
        self.size = 0

    def put(self, t: torch.Tensor) -> int:
        start = self.size
        self.chunks.append(t.detach().float().cpu().contiguous().flatten().half())
        self.size += t.numel()
        return start

    def layers(self, module) -> list[dict]:
        out = []
        for m in fused(module):
            if isinstance(m, nn.Linear):
                out.append(self.linear(m.weight, m.bias))
            elif isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                up = isinstance(m, nn.ConvTranspose2d)
                out.append(
                    {
                        "op": "deconv" if up else "conv",
                        "cin": m.in_channels, "cout": m.out_channels,
                        "k": m.kernel_size[0], "s": m.stride[0], "p": m.padding[0],
                        "w": self.put(m.weight), "b": self.put(m.bias),
                    }
                )  # fmt: skip
            elif isinstance(m, Residual):
                out.append({"op": "residual", "body": self.layers(m.body)})
            elif isinstance(m, nn.ReLU):
                out.append({"op": "relu"})
            elif isinstance(m, nn.Sigmoid):
                out.append({"op": "sigmoid"})
            elif not isinstance(m, (nn.Flatten, nn.Unflatten)):
                # Flatten and Unflatten change only the shape; the page keeps flat arrays.
                raise TypeError(f"cannot export {type(m).__name__}")
        return out

    def linear(self, w, b) -> dict:
        return {
            "op": "linear", "cin": w.shape[1], "cout": w.shape[0],
            "w": self.put(w), "b": self.put(b),
        }  # fmt: skip

    def save(self, folder: Path, name: str, parts: dict) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.json").write_text(json.dumps(parts))
        (folder / f"{name}.bin").write_bytes(torch.cat(self.chunks).numpy().tobytes())


def export_model(model, folder: Path, name: str) -> None:
    model = model.cpu().eval()
    w = Writer()
    if isinstance(model, SkipAutoencoder):
        keys = ("enc1", "enc2", "to_z", "from_z", "dec1", "dec2")
    else:
        keys = ("encoder", "decoder")
    w.save(folder, name, {k: w.layers(getattr(model, k)) for k in keys})


def export_pca(pca, z: int, folder: Path) -> None:
    w, axes = Writer(), pca.axes[:, :z]
    encoder = [w.linear(axes.T, -(pca.mean @ axes))]
    decoder = [w.linear(axes, pca.mean), {"op": "clamp"}]
    w.save(folder, f"pca-{z}", {"encoder": encoder, "decoder": decoder})
