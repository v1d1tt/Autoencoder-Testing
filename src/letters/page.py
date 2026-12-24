"""Write everything the web page needs: models and sample letters.

uv run python -m letters.page
"""

import base64
import json
from pathlib import Path

import torch

from .data import load
from .evaluate import PCA
from .experiments import SIZES, WEIGHTS, build, name
from .export import export_model, export_pca

OUT = Path("web/public")
SEED = 0
# Clear, typical test letters, chosen by eye: (letter, position among the test images of it).
SAMPLES = [("A", 5), ("B", 1), ("G", 9), ("K", 3), ("R", 9), ("S", 4), ("W", 4), ("Z", 4)]


def sample(d, letter: str, i: int) -> torch.Tensor:
    return d.test[(d.test_y == ord(letter) - 65).nonzero()[i, 0]]


def main():
    d = load()
    models = OUT / "models"
    pca = PCA(d.train)
    for z in SIZES:
        export_pca(pca, z, models)
    jobs = [{"kind": k, "z": z, "seed": SEED} for k in ("ann", "cnn", "rescnn") for z in SIZES]
    for job in [*jobs, {"kind": "skip", "z": 32, "seed": SEED}]:
        weights = WEIGHTS / f"{name(job)}.pt"
        if not weights.exists():
            print(f"missing {weights}, skipped")
            continue
        model = build(job)
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        export_model(model, models, f"{job['kind']}-{job['z']}")

    letters = []
    for letter, i in SAMPLES:
        pixels = base64.b64encode(sample(d, letter, i).numpy().tobytes()).decode()
        letters.append({"letter": letter, "pixels": pixels})
    (OUT / "samples.json").write_text(json.dumps(letters))


if __name__ == "__main__":
    main()
