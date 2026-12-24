# Slice 01: the experiment code

## What it does

`uv run python -m letters.experiments` trains every model with the same recipe and writes one JSON file per run.

## How the code flows

1. `data.py` downloads EMNIST Letters, turns the pictures upright and splits them into train, validation and test.
2. `experiments.py` makes the list of runs. A run is a model type, a size and a seed.
3. `models.py` builds the model, and `train.py` trains it for 20 epochs. It keeps the weights with the lowest validation loss.
4. `evaluate.py` scores the redrawn test letters.
5. `experiments.py` saves the scores. A run that already has a file is skipped, so a stopped job continues where it was.

## The scores

- MSE and PSNR: how far the pixels are from the original.
- Readable: a separate classifier reads the redrawn letter. The score is how often it is right.
- Probe: a linear classifier tries to name the letter from the code alone. It shows how much letter meaning the code holds.

## Tools

| Tool | Version | Why |
|---|---|---|
| Python | 3.12 | Supported by every PyTorch build used here |
| PyTorch | 2.16 | Runs on the Mac GPU (MPS) and on the CPU in CI |
| uv | 0.12 | One lock file, so CI installs the same packages |
| pytest with xdist | see `uv.lock` | Tests run in parallel |
| Ruff | see `uv.lock` | Lint and format in one tool |

## Interview questions

**Why three seeds?** The start weights and the batch order are random. With one seed, a small gap between two models can be luck. Three seeds show how much the score moves by itself.

**Why a validation split if there is a test set?** The best epoch is chosen on the validation split. Choosing it on the test set would make the test score too good.

**Why is the picture transposed when it is loaded?** EMNIST stores each picture with rows and columns exchanged. A transpose is enough. My old notebook also mirrored the letters.
