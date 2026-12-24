# How many numbers does a handwritten letter need?

About 32. A 28×28 picture of a letter is 784 numbers. My best model squeezes it into 32 and redraws it, and a separate classifier still reads 93% of the redrawn letters. It reads 94.6% of the real ones.

**[Try it in your browser](https://viditarora.me/Autoencoder-Testing/)**: draw a letter, choose how many numbers to keep, and see what comes back.

https://github.com/user-attachments/assets/ec581ba4-8d5b-431a-a45c-8903d87c4d58

![The same letter G redrawn by four models with 4 to 128 numbers](docs/figures/letters.png)

I first did this as a project for AIMS-DTU, as a member of the ML team in my first year. That version was a Kaggle notebook and a PDF of my learnings. This version repeats the comparison as a controlled experiment, adds new methods, and corrects what I got wrong. The old files are at the tag [`v0-notebook`](https://github.com/v1d1tt/Autoencoder-Testing/tree/v0-notebook).

## What an autoencoder does

An encoder turns a picture into a short list of numbers, called the code. A decoder redraws the picture from the code alone. Nobody labels the data. The model is trained only to make the output look like the input, and the short code forces it to keep what matters.

## The experiment

Every neural model gets the same recipe: 20 epochs, batch size 256, AdamW, a one-cycle learning rate, and the weights from the best validation epoch. Only one thing changes at a time. Each setting runs with three random seeds, which makes 78 training runs, plus PCA as a baseline that needs no gradient training.

The data is EMNIST Letters: 106,080 training, 18,720 validation and 20,800 test pictures, with 26 balanced classes.

| Model | What it is | Parameters with 32 numbers |
|---|---|---|
| PCA | Linear compression, solved directly | 25,872 |
| Dense | Three fully connected layers each way | 1,086,768 |
| CNN | Two convolution layers each way | 115,345 |
| Residual CNN | The CNN with residual blocks added | 162,001 |
| Skip CNN | The CNN with U-Net style shortcuts around the code | 123,793 |
| VAE | The CNN with a code that is pulled towards a normal distribution | 165,553 |
| VQ-VAE | Stores a 7×7 grid of entries from a learned codebook | 18,625 |

Error alone does not say if a letter is still a letter, so I use two more scores. *Readable* is how often an independent classifier names the redrawn letter correctly. *Linear probe* is how well a simple linear classifier names the letter from the code itself.

## Results

![Error and readability for each model and code size](docs/figures/sizes.png)

All tables with their spread over the seeds are in [results/summary.md](results/summary.md).

### Code size matters most, and depth still helps

For the CNN, going from 16 to 32 numbers cuts the error by 57%. Adding residual blocks at 32 numbers cuts it by 29%. The residual CNN is the best model at every size.

### Convolutions do not always win

With 4 to 16 numbers, the dense model beats the plain CNN. They tie at 32, and the CNN wins from 64. The dense model needs 9 times more parameters for that tie. With 128 numbers, even PCA matches the dense model.

### Skip connections make the code useless

The skip model has by far the lowest error, 0.0002. I tested where that comes from by giving its decoder the code of a different letter.

| What the decoder gets | Error (MSE) | Readable |
|---|---|---|
| Its own code and its own shortcuts | 0.00023 | 94.6% |
| The code of another letter | 0.00026 | 94.6% |
| The shortcuts of another letter | 0.16525 | 3.9% |

A wrong code changes almost nothing, so the model ignores it. The shortcuts carry 4,704 numbers for a picture of 784 pixels. This model copies the letter and compresses nothing. The page has this test too, with your own drawing.

### The smallest error is not the most useful code

For both CNNs, the linear probe is best with 16 numbers (78% for the residual CNN). With 128 numbers it falls to 71%, although the error keeps going down. Raw pixels score 66%.

### A VAE is easier to sample, but it does not draw better letters

To make a new letter, you decode a random code. With the plain CNN, codes from a standard normal distribution give nonsense, and the VAE handles them far better. When I fit a Gaussian to the plain CNN's codes first, most of that gap goes away. Samples from every model are still far from real letters.

### Counted in bits, simple rounding is hard to beat

The residual CNN with 32 numbers rounded to 4 bits each needs 128 bits per letter and stays 93% readable. The smallest VQ-VAE needs 196 bits for the same result. The VQ-VAE has 9 times fewer parameters, so this is not a contest between equal models.

## What I learned

Some of my first-year conclusions held up, and some did not.

| What I wrote then | What the controlled runs show |
|---|---|
| Code size often matters more than depth | True in these runs |
| Every CNN beats every dense network | Only with a large enough code. Below 32 numbers, the dense model beats the plain CNN |
| 64 numbers is the best size | There is no best size. The error falls at every step up to 128, and readability levels off near 32 |
| Skip connections make the bottleneck lazy | True, and the swap test proves it. My old proof was weak: I set the shortcuts to zero, which the model had never seen in training |
| My deeper dense network won with fewer parameters | It had twice as many: 946,736 against 443,856. I had also changed the depth and the code size together, with one seed, so that comparison could not show why it won |

What I would tell my first-year self:

- Change one thing at a time. My old notebook changed three and I explained the result with my favourite one.
- Look at the data before the loss. My old loading code mirrored every letter, and the loss looked fine.
- Ask what the score rewards. The skip model had the best number in my PDF and it was the worst compressor.
- Use a simple baseline. PCA takes seconds and it beats the dense network at 128 numbers.

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run pytest
uv run python -m letters.experiments   # downloads EMNIST (562 MB), trains everything
uv run python -m letters.report        # tables and figures
```

The full set takes about three hours on an Apple M5. A stopped run continues where it was.

The page needs Node 24:

```bash
cd web
npm ci
npm run dev
```

The page runs the trained models in your browser with about 130 lines of TypeScript, tested against the PyTorch outputs. Your drawing is not sent anywhere.

How each part works: [experiment code](docs/learning/01-experiment-code.md), [web page](docs/learning/02-web-page.md), [results](docs/learning/03-results.md).

## Limits

- EMNIST letters are small, centred and grey. The sizes here do not carry over to photos.
- The models have different parameter counts, so the comparison between model types is about these exact models.
- The readable score depends on one classifier. It cannot go above the 94.6% that the same classifier gets on real letters by much.

## License

[BSD-3-Clause](LICENSE). The letters come from [EMNIST](https://www.nist.gov/itl/products-and-services/emnist-dataset) (Cohen, Afshar, Tapson and van Schaik, 2017).
