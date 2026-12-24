# Results

Mean ± standard deviation over 3 seeds, on 20,800 test letters.
Real letters score 94.6% readable. A linear probe on the raw pixels scores 65.6%.

## MSE

| Numbers kept | PCA | Dense | CNN | Residual CNN |
| --- | --- | --- | --- | --- |
| 4 | 0.0613 | 0.0358 ± 0.0008 | 0.0449 ± 0.0008 | 0.0338 ± 0.0003 |
| 8 | 0.0476 | 0.0199 ± 0.0002 | 0.0252 ± 0.0006 | 0.0182 ± 0.0001 |
| 16 | 0.0319 | 0.0102 ± 0.0001 | 0.0120 ± 0.0001 | 0.0087 ± 0.0000 |
| 32 | 0.0176 | 0.0052 ± 0.0000 | 0.0051 ± 0.0000 | 0.0036 ± 0.0001 |
| 64 | 0.0078 | 0.0033 ± 0.0000 | 0.0022 ± 0.0000 | 0.0016 ± 0.0000 |
| 128 | 0.0028 | 0.0029 ± 0.0000 | 0.0010 ± 0.0000 | 0.0008 ± 0.0000 |

## PSNR (dB)

| Numbers kept | PCA | Dense | CNN | Residual CNN |
| --- | --- | --- | --- | --- |
| 4 | 12.3 | 15.3 ± 0.1 | 14.1 ± 0.1 | 15.6 ± 0.1 |
| 8 | 13.5 | 18.1 ± 0.0 | 16.9 ± 0.1 | 18.5 ± 0.0 |
| 16 | 15.4 | 21.1 ± 0.0 | 20.3 ± 0.1 | 21.7 ± 0.0 |
| 32 | 18.3 | 23.8 ± 0.0 | 24.0 ± 0.0 | 25.4 ± 0.1 |
| 64 | 22.0 | 25.6 ± 0.0 | 27.3 ± 0.0 | 28.7 ± 0.0 |
| 128 | 26.4 | 26.1 ± 0.0 | 30.7 ± 0.0 | 31.8 ± 0.0 |

## Readable (%)

| Numbers kept | PCA | Dense | CNN | Residual CNN |
| --- | --- | --- | --- | --- |
| 4 | 14.0 | 65.2 ± 1.8 | 50.1 ± 1.7 | 72.2 ± 0.8 |
| 8 | 32.9 | 83.0 ± 0.2 | 76.2 ± 1.6 | 85.1 ± 0.2 |
| 16 | 62.6 | 89.8 ± 0.0 | 87.5 ± 0.2 | 90.5 ± 0.0 |
| 32 | 86.9 | 92.9 ± 0.1 | 92.4 ± 0.2 | 93.4 ± 0.1 |
| 64 | 93.6 | 93.9 ± 0.0 | 94.1 ± 0.1 | 94.3 ± 0.0 |
| 128 | 94.5 | 94.0 ± 0.0 | 94.5 ± 0.0 | 94.5 ± 0.0 |

## Linear probe (%)

| Numbers kept | PCA | Dense | CNN | Residual CNN |
| --- | --- | --- | --- | --- |
| 4 | 28.4 | 50.2 ± 2.6 | 45.2 ± 1.0 | 55.6 ± 1.7 |
| 8 | 46.3 | 62.9 ± 0.8 | 65.7 ± 1.3 | 72.5 ± 0.9 |
| 16 | 59.5 | 68.4 ± 0.5 | 73.7 ± 0.6 | 78.0 ± 0.6 |
| 32 | 66.6 | 66.3 ± 0.2 | 71.3 ± 0.2 | 72.7 ± 0.2 |
| 64 | 69.8 | 68.6 ± 0.2 | 70.5 ± 0.3 | 70.4 ± 0.3 |
| 128 | 70.4 | 72.4 ± 0.2 | 70.8 ± 0.2 | 71.3 ± 0.2 |

## Parameters

| Numbers kept | PCA | Dense | CNN | Residual CNN |
| --- | --- | --- | --- | --- |
| 4 | 3,920 | 1,072,404 | 27,509 | 74,165 |
| 8 | 7,056 | 1,074,456 | 40,057 | 86,713 |
| 16 | 13,328 | 1,078,560 | 65,153 | 111,809 |
| 32 | 25,872 | 1,086,768 | 115,345 | 162,001 |
| 64 | 50,960 | 1,103,184 | 215,729 | 262,385 |
| 128 | 101,136 | 1,136,016 | 416,497 | 463,153 |

## Skip connections: the swap test

| What the decoder gets | MSE | Readable (%) |
| --- | --- | --- |
| Nothing changed | 0.00023 ± 0.00001 | 94.6 ± 0.0 |
| Code of another letter | 0.00026 ± 0.00001 | 94.6 ± 0.0 |
| Average code | 0.00024 ± 0.00001 | 94.6 ± 0.0 |
| Skips of another letter | 0.16525 ± 0.00024 | 3.9 ± 0.1 |
| Skips set to zero | 0.10945 ± 0.00436 | 3.8 ± 0.0 |
| Average skips | 0.09243 ± 0.00181 | 3.9 ± 0.2 |
| Plain CNN, code of another letter | 0.16139 ± 0.00019 | 3.8 ± 0.1 |

## New letters from random codes

Lower is better. Two sets of real letters are 1.6 apart.

| Model, 32 numbers | MSE | KL (bits) | Distance, N(0, 1) | Distance, fitted Gaussian |
| --- | --- | --- | --- | --- |
| Plain CNN | 0.0051 ± 0.0000 |  | 1430 ± 419 | 291 ± 2 |
| VAE, beta 0.03 | 0.0050 ± 0.0000 | 114 ± 0 | 377 ± 16 | 279 ± 5 |
| VAE, beta 0.1 | 0.0053 ± 0.0001 | 78 ± 0 | 289 ± 4 | 269 ± 3 |
| VAE, beta 0.3 | 0.0067 ± 0.0001 | 49 ± 0 | 257 ± 2 | 260 ± 1 |
| VAE, beta 1.0 | 0.0136 ± 0.0000 | 24 ± 0 | 267 ± 3 | 298 ± 3 |

## Bits per letter

| Model | Bits per letter | MSE | Readable (%) |
| --- | --- | --- | --- |
| Residual CNN, 16 numbers of 3 bits | 48 | 0.0197 ± 0.0002 | 87.6 ± 0.3 |
| Residual CNN, 16 numbers of 4 bits | 64 | 0.0113 ± 0.0001 | 90.1 ± 0.1 |
| Residual CNN, 16 numbers of 6 bits | 96 | 0.0089 ± 0.0000 | 90.5 ± 0.0 |
| Residual CNN, 32 numbers of 3 bits | 96 | 0.0108 ± 0.0001 | 91.8 ± 0.1 |
| Residual CNN, 32 numbers of 4 bits | 128 | 0.0053 ± 0.0001 | 93.2 ± 0.1 |
| Residual CNN, 32 numbers of 6 bits | 192 | 0.0037 ± 0.0001 | 93.4 ± 0.0 |
| Residual CNN, 64 numbers of 3 bits | 192 | 0.0063 ± 0.0001 | 93.6 ± 0.1 |
| VQ-VAE, 16 codebook entries | 196 | 0.0056 ± 0.0002 | 93.1 ± 0.1 |
| Residual CNN, 64 numbers of 4 bits | 256 | 0.0027 ± 0.0000 | 94.2 ± 0.0 |
| VQ-VAE, 64 codebook entries | 294 | 0.0033 ± 0.0001 | 93.9 ± 0.1 |
| Residual CNN, 64 numbers of 6 bits | 384 | 0.0017 ± 0.0000 | 94.3 ± 0.0 |
| VQ-VAE, 256 codebook entries | 392 | 0.0023 ± 0.0000 | 94.2 ± 0.0 |
