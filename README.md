# How many numbers does a handwritten letter need?

Autoencoder experiments on EMNIST Letters in PyTorch. An autoencoder squeezes a 28×28 picture of a letter into a few numbers, then redraws the letter from only those numbers.

**[Try it in your browser](https://v1d1tt.github.io/Autoencoder-Testing/)**: draw a letter and choose how many numbers to keep.

I first did this as a project for AIMS-DTU, as a member of the ML team in my first year. The original Kaggle notebook is kept at the tag [`v0-notebook`](https://github.com/v1d1tt/Autoencoder-Testing/tree/v0-notebook). I am now repeating the comparison with controlled experiments. Results will go here.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python -m letters.experiments
```

The last command downloads EMNIST from NIST (562 MB) on the first run.

To run the page, you need Node 24:

```bash
cd web
npm ci
npm run dev
```

## License

[BSD-3-Clause](LICENSE). The letters come from [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) (Cohen, Afshar, Tapson and van Schaik, 2017).
