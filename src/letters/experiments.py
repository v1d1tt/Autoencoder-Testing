"""Run every experiment. One JSON file per run, so a stopped run continues where it was.

uv run python -m letters.experiments              all runs, one after the other
uv run python -m letters.experiments --shard 0/2  half of them, for two terminals
"""

import argparse
import json
import math
import time
from pathlib import Path

import torch

from .data import Letters, load
from .evaluate import (
    PCA,
    apply,
    frechet,
    linear_probe,
    mse_per_image,
    psnr,
    quantise,
)
from .models import VAE, VQVAE, Autoencoder, Classifier, SkipAutoencoder
from .train import EPOCHS, device, fit, to_float

SIZES = [4, 8, 16, 32, 64, 128]
SEEDS = [0, 1, 2]
BETAS = [0.03, 0.1, 0.3, 1.0]
CODEBOOKS = [16, 64, 256]
BITS = [2, 3, 4, 6, 8]
PROBE_TRAIN = 20_000

RESULTS = Path("results/runs")
WEIGHTS = Path("runs")


def build(job: dict) -> torch.nn.Module:
    kind = job["kind"]
    if kind == "vae":
        return VAE(job["z"], job["beta"])
    if kind == "vqvae":
        return VQVAE(job["k"])
    if kind == "skip":
        return SkipAutoencoder(job["z"])
    if kind == "classifier":
        return Classifier()
    return Autoencoder(kind, job["z"])


def name(job: dict) -> str:
    return "-".join(str(v) if k == "kind" else f"{k}{v}" for k, v in job.items())


def jobs() -> list[dict]:
    out = [{"kind": "pca", "z": z} for z in SIZES]
    for seed in SEEDS:
        out += [{"kind": "skip", "z": 32, "seed": seed}]
        out += [{"kind": k, "z": z, "seed": seed} for z in SIZES for k in ("ann", "cnn", "rescnn")]
        out += [{"kind": "vae", "z": 32, "beta": b, "seed": seed} for b in BETAS]
        out += [{"kind": "vqvae", "k": k, "seed": seed} for k in CODEBOOKS]
    return out


def image_scores(recon, x, y, reader) -> dict:
    mse = mse_per_image(recon, x)
    read = torch.cat([reader(r).argmax(1) for r in recon.split(2000)])
    return {
        "mse": mse.mean().item(),
        "psnr": psnr(mse).mean().item(),
        "readable": (read == y).float().mean().item(),
    }


def features(reader, images):
    return torch.cat([reader.features(i) for i in images.split(2000)])


def decode_all(decode, z):
    return torch.cat([decode(c) for c in z.split(2000)])


@torch.no_grad()
def swap_test(model, x, y, reader, seed: int) -> dict:
    """Give the decoder another letter's code, or another letter's skips. See which one matters."""
    g = torch.Generator().manual_seed(seed)
    other = torch.randperm(len(x), generator=g).to(x.device)
    if not isinstance(model, SkipAutoencoder):
        z = decode_all(model.encode, x)
        return {"code_swapped": image_scores(decode_all(model.decode, z[other]), x, y, reader)}

    parts = [torch.cat(p) for p in zip(*(model.features(c) for c in x.split(2000)), strict=True)]
    z, s1, s2 = parts

    def run(z, s1, s2):
        chunks = zip(z.split(2000), s1.split(2000), s2.split(2000), strict=True)
        return image_scores(torch.cat([model.decode(*c) for c in chunks]), x, y, reader)

    return {
        "code_swapped": run(z[other], s1, s2),
        "code_mean": run(z.mean(0, keepdim=True).expand_as(z), s1, s2),
        "skips_swapped": run(z, s1[other], s2[other]),
        "skips_zero": run(z, torch.zeros_like(s1), torch.zeros_like(s2)),
        "skips_mean": run(
            z, s1.mean(0, keepdim=True).expand_as(s1), s2.mean(0, keepdim=True).expand_as(s2)
        ),
    }


def sample_scores(decode, codes, x_features, reader, seed: int) -> dict:
    """Make new letters from random codes; compare them with real test letters."""
    g = torch.Generator().manual_seed(seed)
    eps = torch.randn(10_000, codes.shape[1], generator=g)
    c = codes.cpu().double()
    root = torch.linalg.cholesky(torch.cov(c.T) + 1e-8 * torch.eye(c.shape[1]))
    fitted = (eps.double() @ root.T + c.mean(0)).float()
    out = {}
    for key, z in {"prior": eps, "fitted": fitted}.items():
        made = decode_all(decode, z.to(codes.device))
        out[f"frechet_{key}"] = frechet(features(reader, made), x_features)
    return out


def run(job: dict, d: Letters, reader, epochs: int) -> dict:
    dev = device()
    start = time.time()
    x, y = to_float(d.test).to(dev), d.test_y.to(dev)
    probe_x, probe_y = d.train[:PROBE_TRAIN].to(dev), d.train_y[:PROBE_TRAIN].to(dev)
    out = {"job": job}

    if job["kind"] == "pca":
        encode, decode = PCA(d.train).model(job["z"], dev)
        out["params"] = 784 * job["z"] + 784
    else:
        torch.manual_seed(job["seed"])
        model = build(job).to(dev)
        out["params"] = sum(p.numel() for p in model.parameters())
        out["history"] = fit(model, d.train, d.val, job["seed"], epochs=epochs)
        encode, decode = model.encode, model.decode
        WEIGHTS.mkdir(exist_ok=True)
        torch.save(model.state_dict(), WEIGHTS / f"{name(job)}.pt")

    kind = job["kind"]
    with torch.no_grad():
        codes, probe_codes = decode_all(encode, x), apply(encode, probe_x)
        recon = decode_all(model, x) if kind == "skip" else decode_all(decode, codes)
        out["test"] = image_scores(recon, x, y, reader)
        if kind == "vqvae":
            used = torch.bincount(codes.flatten().cpu(), minlength=job["k"]).double()
            p = used / used.sum()
            out["bits"] = 49 * math.log2(job["k"])
            out["perplexity"] = math.exp(-(p * p.clamp_min(1e-12).log()).sum().item())
            codes, probe_codes = (model.codebook[c].flatten(1) for c in (codes, probe_codes))
        if kind == "vae":
            kl = torch.cat([model.kl(c) for c in x.split(2000)]).mean(0)
            out["kl_bits"] = kl.sum().item() / math.log(2)
            out["active_dims"] = int((kl > 0.05).sum())
        if kind in ("pca", "ann", "cnn", "rescnn"):
            low, high = (
                torch.quantile(probe_codes.cpu(), q, dim=0).to(dev) for q in (0.001, 0.999)
            )
            out["quantised"] = {
                b: image_scores(decode_all(decode, quantise(codes, low, high, b)), x, y, reader)
                for b in BITS
            }
        if job.get("z") == 32 and kind in ("cnn", "skip"):
            out["swap"] = swap_test(model, x, y, reader, job["seed"])
        if job.get("z") == 32 and kind in ("cnn", "vae"):
            real = features(reader, x)
            out.update(sample_scores(decode, probe_codes, real, reader, job["seed"]))
    out["probe"] = linear_probe(probe_codes, probe_y, codes, y)
    out["seconds"] = time.time() - start
    return out


def get_reader(d: Letters, epochs: int):
    path = WEIGHTS / "classifier.pt"
    model = Classifier().to(device())
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True, map_location=device()))
        return model.eval()
    torch.manual_seed(100)
    model = Classifier().to(device())
    fit(model, d.train, d.val, 100, labels=(d.train_y, d.val_y), epochs=epochs)
    WEIGHTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), path)
    return model


def references(d: Letters, reader) -> dict:
    """What the scores look like for real letters and raw pixels."""
    dev = device()
    x, y = to_float(d.test).to(dev), d.test_y.to(dev)
    v, t = to_float(d.val).to(dev), to_float(d.train[:PROBE_TRAIN]).to(dev)
    with torch.no_grad():
        readable = image_scores(x, x, y, reader)["readable"]
        floor = frechet(features(reader, v[:10_000]), features(reader, x))
    pixels = linear_probe(t.flatten(1), d.train_y[:PROBE_TRAIN].to(dev), x.flatten(1), y)
    return {"readable": readable, "frechet_real": floor, "probe_pixels": pixels}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", default="0/1")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--only", help="run only the jobs whose name starts with this")
    a = p.parse_args()
    i, n = map(int, a.shard.split("/"))
    d = load()
    RESULTS.mkdir(parents=True, exist_ok=True)
    reader = get_reader(d, a.epochs)
    ref = RESULTS.parent / "references.json"
    if not ref.exists():
        ref.write_text(json.dumps(references(d, reader), indent=1) + "\n")
    for job in [j for j in jobs() if name(j).startswith(a.only or "")][i::n]:
        path = RESULTS / f"{name(job)}.json"
        if path.exists():
            continue
        out = run(job, d, reader, a.epochs)
        path.write_text(json.dumps(out, indent=1) + "\n")
        t = out["test"]
        print(
            f"{name(job)}: mse {t['mse']:.5f} readable {t['readable']:.3f} "
            f"probe {out['probe']:.3f} {out['seconds']:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
