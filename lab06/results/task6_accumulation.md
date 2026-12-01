# Task 6: gradient accumulation (64 × 4) vs real batch 256

Adam lr 1e-3, 5 epochs, same seed and shuffling. Loss of each micro-batch is scaled by its share of the effective batch, and `optimizer.step()` runs once per 4 micro-batches.

| epoch | train loss 64×4 | train loss 256 | val acc 64×4 | val acc 256 | samples/s 64×4 | samples/s 256 |
|---|---|---|---|---|---|---|
| 1 | 0.62689 | 0.62689 | 84.72 % | 84.64 % | 2931 | 3153 |
| 2 | 0.38618 | 0.38620 | 85.76 % | 85.76 % | 6322 | 6253 |
| 3 | 0.33962 | 0.33962 | 87.78 % | 87.80 % | 6228 | 6367 |
| 4 | 0.31164 | 0.31166 | 88.60 % | 88.62 % | 5297 | 7439 |
| 5 | 0.28985 | 0.28984 | 89.16 % | 89.16 % | 5430 | 6227 |

- max |val loss difference| over all epochs: **2.24e-04**
- test accuracy: 64×4 = 88.65 %, 256 = 88.66 %
- peak RSS: 64×4 = 458 MB, 256 = 510 MB
