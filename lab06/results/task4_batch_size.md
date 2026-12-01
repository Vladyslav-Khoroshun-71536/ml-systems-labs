# Task 4: batch-size study

Adam lr 1e-3, 5 epochs, num_workers = 2. Each run is a separate process, so the peak resident memory (RSS) belongs to that batch size only. 'Peak growth' = peak RSS minus RSS after the model and data were set up (activations, gradients, batch tensors).

| batch size | steps/epoch | throughput (samples/s) | peak RSS (MB) | peak growth during training (MB) | val acc (5 ep) | test acc (5 ep) |
|---|---|---|---|---|---|---|
| 32 | 1719 | 3318 | 459 | 49 | 90.76 % | 90.51 % |
| 64 | 860 | 4428 | 458 | 49 | 90.24 % | 89.59 % |
| 128 | 430 | 5841 | 478 | 69 | 89.56 % | 89.03 % |
| 256 | 215 | 6136 | 509 | 99 | 89.16 % | 88.66 % |
| 512 | 108 | 6336 | 550 | 141 | 88.04 % | 87.60 % |
