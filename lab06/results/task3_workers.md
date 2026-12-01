# Task 3: num_workers study

Batch 128, Adam, 2 epochs each, persistent workers. Epoch 1 includes worker start-up; the last epoch is the steady state.

| num_workers | epoch 1 time (s) | epoch 2 time (s) | steady samples/s | val acc |
|---|---|---|---|---|
| 0 | 22.0 | 21.8 | 2528 | 0.8816 |
| 1 | 17.7 | 11.6 | 4731 | 0.8816 |
| 2 | 18.2 | 8.7 | 6349 | 0.8816 |
| 4 | 27.2 | 10.1 | 5440 | 0.8816 |
| 8 | 42.0 | 9.9 | 5534 | 0.8816 |

Fastest steady state: **num_workers = 2**.
