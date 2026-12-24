# Slice 02: the page

## What it does

You draw a letter, choose how many numbers to keep, and see the letter redrawn from them. The models run in the browser. No server gets the drawing.

## How the code flows

1. `src/letters/page.py` loads the seed 0 weights and calls `export.py`. Each model becomes a list of layers (`.json`) and its weights as 16-bit floats (`.bin`).
2. `web/src/draw.ts` crops the drawing to its ink, scales it and centres it with a 2 pixel margin, as EMNIST does.
3. `web/src/model.ts` loads a model once and keeps it. `web/src/nn.ts` runs the layers.
4. `web/src/main.ts` connects the controls to the models and paints the results.
5. On `main`, CI tests the page and publishes it to GitHub Pages.

## Why these tools

| Tool | Version | Why |
|---|---|---|
| TypeScript, no framework | 7.1 | One page with little state. A framework would add code and no feature |
| Own layers, no ONNX Runtime Web | about 130 lines | The runtime is 14.8 MB. The models that load first are about 0.5 MB |
| Vite | 8.4 | Development server and build with almost no config |
| Vitest | 5.1 | Compares the layers with PyTorch outputs |
| Playwright | 1.66 | Tests the page in Chromium at desktop size and in WebKit at phone size |

## Interview questions

**How do you know that the browser gives the same answer as PyTorch?** `make_fixtures.py` saves the inputs and outputs of five small models. The tests run the same inputs through the TypeScript layers and compare the results.

**What is batch norm folding?** After training, batch norm is a fixed scale and shift. That can be multiplied into the weights of the layer before it. The result is the same and the browser needs one layer type less.

**What happens if you move the slider quickly?** Each redraw gets a number. When a model arrives late, its number is old and the result is dropped, so an old picture cannot replace a new one.
