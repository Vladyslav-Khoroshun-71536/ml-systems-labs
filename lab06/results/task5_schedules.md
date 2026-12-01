# Task 5: learning-rate schedules and optimizers

Equal budget: 10 epochs, batch 128, same seed and data order for every run.

| optimizer | start lr | scheduler | final lr | best val acc | final val loss | test acc |
|---|---|---|---|---|---|---|
| SGD + momentum 0.9 | 0.05 | StepLR(4, 0.1) | 5.0e-04 | 91.64 % (ep 10) | 0.2389 | 91.22 % |
| SGD + momentum 0.9 | 0.05 | CosineAnnealingLR | 1.2e-03 | 91.68 % (ep 10) | 0.2358 | 91.51 % |
| SGD + momentum 0.9 | 0.05 | ReduceLROnPlateau(0.5, 1) | 2.5e-02 | 91.38 % (ep 10) | 0.2485 | 91.13 % |
| Adam | 0.001 | StepLR(4, 0.1) | 1.0e-05 | 90.42 % (ep 10) | 0.2750 | 89.72 % |
| Adam | 0.001 | CosineAnnealingLR | 2.4e-05 | 90.76 % (ep 10) | 0.2635 | 90.28 % |
| Adam | 0.001 | ReduceLROnPlateau(0.5, 1) | 1.0e-03 | 91.02 % (ep 9) | 0.2572 | 90.28 % |
