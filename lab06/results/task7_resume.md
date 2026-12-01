# Task 7: interrupt at epoch 3 and resume from checkpoint

The run stops after epoch 3 (`train.stop_after_epoch=3`), the process exits, and a new process continues with `checkpoint.resume=true`. The checkpoint holds model, optimizer and scheduler state, the epoch number, the history, the DataLoader shuffling generator and the Python / NumPy / torch RNG states. The resumed run writes to the same MLflow run id, so its curves are one line.

| epoch | source | train loss (uninterrupted) | train loss (interrupted + resumed) | val acc (uninterrupted) | val acc (resumed) |
|---|---|---|---|---|---|
| 1 | before crash | 0.527929 | 0.527929 | 84.02 % | 84.02 % |
| 2 | before crash | 0.352436 | 0.352436 | 88.16 % | 88.16 % |
| 3 | before crash | 0.308173 | 0.308173 | 89.00 % | 89.00 % |
| 4 | after resume | 0.284700 | 0.284700 | 89.68 % | 89.68 % |
| 5 | after resume | 0.264497 | 0.264497 | 89.56 % | 89.56 % |
| 6 | after resume | 0.250087 | 0.250087 | 90.06 % | 90.06 % |

- max |val loss difference| vs the uninterrupted run: **0.00e+00**
- same MLflow run before and after the crash: True (`751d0008777d47799ad191d8c129b24b`)
