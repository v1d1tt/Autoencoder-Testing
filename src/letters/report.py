"""Average the seeds, write results/summary.md and draw the figures.

uv run python -m letters.report
"""

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .data import load
from .evaluate import PCA
from .experiments import BETAS, BITS, CODEBOOKS, RESULTS, SEEDS, SIZES, WEIGHTS, build, jobs, name
from .page import SAMPLES, sample

FIGURES = Path("docs/figures")
SURFACE, TEXT, SOFT, GRID = "#ffffff", "#1f1f1f", "#666666", "#e6e6e6"
KINDS = {
    "pca": ("PCA", "#f2a600", "D"),
    "ann": ("Dense", "#f47230", "s"),
    "cnn": ("CNN", "#257de0", "o"),
    "rescnn": ("Residual CNN", "#00b894", "^"),
}


def read_runs() -> dict[str, list[dict]]:
    """All seeds of one experiment under one key, such as 'cnn-z32'."""
    groups = defaultdict(list)
    for job in jobs():
        path = RESULTS / f"{name(job)}.json"
        key = name({k: v for k, v in job.items() if k != "seed"})
        if path.exists():
            groups[key].append(json.loads(path.read_text()))
    return groups


def stats(runs: list[dict], *path: str) -> tuple[float, float]:
    """Mean and spread (standard deviation over the seeds) of one score."""
    values = []
    for run in runs:
        for key in path:
            run = run[key]
        values.append(run)
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def cell(runs, *path, digits=4, scale=1) -> str:
    mean, sd = stats(runs, *path)
    spread = f" ± {sd * scale:.{digits}f}" if len(runs) > 1 else ""
    return f"{mean * scale:.{digits}f}{spread}"


def table(head: list[str], rows: list[list[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines) + "\n"


def summary(g) -> str:
    ref = json.loads((RESULTS.parent / "references.json").read_text())
    out = ["# Results\n"]
    out.append(f"Mean ± standard deviation over {len(SEEDS)} seeds, on 20,800 test letters.")
    out.append(
        f"Real letters score {100 * ref['readable']:.1f}% readable. "
        f"A linear probe on the raw pixels scores {100 * ref['probe_pixels']:.1f}%.\n"
    )
    labels = [k[0] for k in KINDS.values()]
    for title, path, digits, scale in (
        ("MSE", ("test", "mse"), 4, 1),
        ("PSNR (dB)", ("test", "psnr"), 1, 1),
        ("Readable (%)", ("test", "readable"), 1, 100),
        ("Linear probe (%)", ("probe",), 1, 100),
        ("Parameters", ("params",), 0, 1),
    ):
        rows = []
        for z in SIZES:
            runs = [g[f"{k}-z{z}"] for k in KINDS]
            if title == "Parameters":
                cells = [f"{r[0]['params']:,}" for r in runs]
            else:
                cells = [cell(r, *path, digits=digits, scale=scale) for r in runs]
            rows.append([str(z), *cells])
        out += [f"## {title}\n", table(["Numbers kept", *labels], rows)]

    rows = [
        [
            label,
            cell(g["skip-z32"], *path, "mse", digits=5),
            cell(g["skip-z32"], *path, "readable", digits=1, scale=100),
        ]
        for label, path in (
            ("Nothing changed", ("test",)),
            ("Code of another letter", ("swap", "code_swapped")),
            ("Average code", ("swap", "code_mean")),
            ("Skips of another letter", ("swap", "skips_swapped")),
            ("Skips set to zero", ("swap", "skips_zero")),
            ("Average skips", ("swap", "skips_mean")),
        )
    ]
    rows.append(
        [
            "Plain CNN, code of another letter",
            cell(g["cnn-z32"], "swap", "code_swapped", "mse", digits=5),
            cell(g["cnn-z32"], "swap", "code_swapped", "readable", digits=1, scale=100),
        ]
    )
    head = ["What the decoder gets", "MSE", "Readable (%)"]
    out += ["## Skip connections: the swap test\n", table(head, rows)]

    rows = [
        [
            label,
            cell(g[key], "test", "mse"),
            cell(g[key], "kl_bits", digits=0) if "vae" in key else "",
            cell(g[key], "frechet_prior", digits=0),
            cell(g[key], "frechet_fitted", digits=0),
        ]
        for label, key in (
            ("Plain CNN", "cnn-z32"),
            *((f"VAE, beta {b}", f"vae-z32-beta{b}") for b in BETAS),
        )
    ]
    head = [
        "Model, 32 numbers",
        "MSE",
        "KL (bits)",
        "Distance, N(0, 1)",
        "Distance, fitted Gaussian",
    ]
    out += [
        "## New letters from random codes\n",
        f"Lower is better. Two sets of real letters are {ref['frechet_real']:.1f} apart.\n",
        table(head, rows),
    ]

    rows = [
        [
            f"VQ-VAE, {k} codebook entries",
            f"{g[f'vqvae-k{k}'][0]['bits']:.0f}",
            cell(g[f"vqvae-k{k}"], "test", "mse"),
            cell(g[f"vqvae-k{k}"], "test", "readable", digits=1, scale=100),
        ]
        for k in CODEBOOKS
    ]
    rows += [
        [
            f"Residual CNN, {z} numbers of {b} bits",
            str(z * b),
            cell(g[f"rescnn-z{z}"], "quantised", str(b), "mse"),
            cell(g[f"rescnn-z{z}"], "quantised", str(b), "readable", digits=1, scale=100),
        ]
        for z in (16, 32, 64)
        for b in BITS
        if b in (3, 4, 6)
    ]
    rows.sort(key=lambda r: int(r[1]))
    head = ["Model", "Bits per letter", "MSE", "Readable (%)"]
    out += ["## Bits per letter\n", table(head, rows)]
    return "\n".join(out)


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SOFT, length=0)


def draw_sizes(g) -> None:
    ref = json.loads((RESULTS.parent / "references.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    panels = (
        (axes[0], "Error (MSE), lower is better", "mse", 1),
        (axes[1], "Redrawn letters that can still be read (%)", "readable", 100),
    )
    for ax, title, key, scale in panels:
        style(ax)
        for kind, (label, color, marker) in KINDS.items():
            points = [stats(g[f"{kind}-z{z}"], "test", key) for z in SIZES]
            mean = [m * scale for m, _ in points]
            ax.errorbar(
                SIZES, mean, [s * scale for _, s in points],
                color=color, marker=marker, markersize=8, linewidth=2,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=label,
            )  # fmt: skip
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES, [str(z) for z in SIZES])
        ax.minorticks_off()
        ax.set_xlabel("Numbers kept", color=SOFT)
        ax.set_title(title, loc="left", color=TEXT, fontsize=12, pad=12)
    axes[0].set_yscale("log")
    axes[0].set_yticks([0.001, 0.003, 0.01, 0.03], ["0.001", "0.003", "0.01", "0.03"])
    axes[0].minorticks_off()
    axes[1].axhline(100 * ref["readable"], color=SOFT, linewidth=1.2, linestyle=(0, (4, 3)))
    axes[1].text(4, 100 * ref["readable"] + 1.5, "real letters", color=SOFT, fontsize=10)
    axes[1].set_ylim(0, 105)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=4, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=4)
    fig.savefig(FIGURES / "sizes.png", dpi=160)
    plt.close(fig)


@torch.no_grad()
def draw_letters(d) -> None:
    """The same test letter, redrawn by each model at each size (seed 0)."""
    pca = PCA(d.train)
    x = sample(d, *SAMPLES[2])[None, None].float() / 255
    fig, axes = plt.subplots(
        len(KINDS), len(SIZES) + 1, figsize=(11, 6.4), facecolor=SURFACE, squeeze=False
    )
    for row, (kind, (label, _, _)) in enumerate(KINDS.items()):
        pictures = [x]
        for z in SIZES:
            if kind == "pca":
                encode, decode = pca.model(z, "cpu")
                pictures.append(decode(encode(x)))
            else:
                job = {"kind": kind, "z": z, "seed": 0}
                model = build(job)
                weights = torch.load(WEIGHTS / f"{name(job)}.pt", weights_only=True)
                model.load_state_dict(weights)
                pictures.append(model.eval()(x))
        for col, (ax, picture) in enumerate(zip(axes[row], pictures, strict=True)):
            ax.imshow(picture[0, 0], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if row == 0:
                ax.set_title("Original" if col == 0 else str(SIZES[col - 1]), color=TEXT)
        axes[row][0].set_ylabel(label, color=TEXT, fontsize=12)
    fig.tight_layout(pad=0.6)
    fig.savefig(FIGURES / "letters.png", dpi=110)
    plt.close(fig)


def main():
    g = read_runs()
    missing = [name(j) for j in jobs() if not (RESULTS / f"{name(j)}.json").exists()]
    if missing:
        print(f"{len(missing)} runs are not finished: {', '.join(missing[:5])} ...")
    FIGURES.mkdir(parents=True, exist_ok=True)
    (RESULTS.parent / "summary.md").write_text(summary(g))
    draw_sizes(g)
    draw_letters(load())


if __name__ == "__main__":
    main()
