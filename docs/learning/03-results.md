# Slice 03: results

## How the code flows

`uv run python -m letters.report` reads `results/runs/*.json`, groups the three seeds of each setting, and writes `results/summary.md` and the two figures. No number in the tables is typed by hand.

## Why each score exists

- MSE and PSNR reward exact pixels. A blurry letter can score well and still be hard to read.
- Readable uses a classifier that was trained on real letters only. It does not know the autoencoders.
- The linear probe is weak on purpose. If a linear model can name the letter from the code, the code itself is well organised.
- The Fréchet distance compares two sets of pictures through the classifier's features. It scores generated letters, where no original exists.

## Interview questions

**Why does the skip model fail the swap test?** The decoder gets the encoder's feature maps, 16×14×14 and 32×7×7, which is 4,704 numbers. They hold the whole picture, so training never needs the code.

**Why is swapping better than setting to zero?** Zeros never appear in training. A bad picture could mean that the shortcuts matter, or only that the input is strange. Another letter's shortcuts are normal inputs, so the result has one explanation.

**Why is the probe best with 16 numbers?** A small code has room only for the large shape, and the large shape decides the letter. A large code also stores stroke width, slant and noise, which a linear model must ignore.

**Why does the plain autoencoder draw nonsense from random codes?** Nothing in its training says where codes should be. Random codes land in places that no real letter uses. The VAE's KL term pulls the codes towards one known distribution.
