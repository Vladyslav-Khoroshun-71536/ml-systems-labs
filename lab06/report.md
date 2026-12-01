# Lab 6 — Training pipelines

```powershell
python -m pip install -r requirements.txt
python experiments.py            # tasks 2-7 (42 min on my laptop)
python experiments.py --quick    # 5,000-image subset, checks that everything runs
mlflow ui --backend-store-uri sqlite:///mlflow.db    # open http://127.0.0.1:5000
```

| File | Content |
|---|---|
| [`config.yaml`](config.yaml) | The single config object: seed, data, model, optimizer, scheduler, accumulation, checkpointing, MLflow |
| [`train.py`](train.py) | Task 1: YAML-driven training. `python train.py --set train.batch_size=256` overrides any key |
| [`experiments.py`](experiments.py) | Tasks 2–7. Every run is a separate `train.py` process with a few `--set` overrides |
| `results/task2_profile.md` … `task7_resume.md` | Study tables (generated) |
| `results/figures/*.png` | Plots (generated) |
| `mlflow.db`, `mlruns/` | MLflow tracking database and artifacts (all runs) |

- **Model:** the best one from Lab 3, the **CNN** (Conv 1→16 → Conv 16→32 → Linear 1568→10), 20,490 parameters, 89.3 % test accuracy in Lab 3.
- **Data:** Fashion-MNIST split 55k / 5k / 10k (train / validation / test), the same as in Lab 3.
- **Machine:** Windows laptop, CPU only (Intel 12th gen, 8 threads), Python 3.11, PyTorch 2.3.1, MLflow 2.14.1.

## 1. YAML-driven pipeline, checkpoints, MLflow

- **One config object.** Every setting lives in `config.yaml`, and nothing is hard-coded in the training code. An experiment changes only keys, e.g. `--set train.optimizer.name=sgd train.scheduler.name=cosine`. The full config of each run is logged to MLflow, so any result can be re-run exactly.
- **Seed.** `seed: 42` fixes Python, NumPy and torch, the 55k/5k split, and the shuffling generator. Runs that differ only in `num_workers` reach identical accuracy (task 3), which shows the pipeline is deterministic.
- **Checkpoints.** `checkpoints/<run>/last.pt` is saved after every epoch. It contains:
  - model, optimizer and scheduler state;
  - the epoch number and the history;
  - the sampler's shuffling generator and all RNG states;
  - the MLflow run id.
- **MLflow** (SQLite backend `mlflow.db`, experiment `lab06`) logs:
  - **params**: the flattened config, number of parameters, torch threads;
  - **metrics** per epoch: train/val loss, val accuracy, lr, epoch time, samples/s; and at the end test loss/accuracy and peak RSS;
  - **artifacts**: `config.yaml`, `history.json`, a curves PNG and the trained weights.

## 2. Profiling one epoch

`torch.profiler` records one full epoch (430 batches of 128). Each phase in `train_epoch` is wrapped in `record_function`, and the table shows the CPU time of each phase summed over the epoch.

| num_workers | data loading | forward | backward | optimizer step |
|---|---:|---:|---:|---:|
| 0 | **14.36 s (64.4 %)** | 3.09 s (13.9 %) | 4.13 s (18.5 %) | 0.71 s (3.2 %) |
| 2 | **0.30 s (3.5 %)** | 3.17 s (37.7 %) | 4.19 s (49.8 %) | 0.75 s (9.0 %) |

![Profile](results/figures/task2_profile.png)

- **With 0 workers the epoch is data-bound.** Almost two thirds of the time goes to preparing images (`ToTensor` + `Normalize`, one Python call per image) in the same process that trains.
- **With 2 workers** that work moves to other processes. Data loading drops from 14.4 s to 0.3 s, which is just waiting for an already-prepared batch. Forward and backward did not change (3.1 s and 4.1 s), so the epoch becomes **compute-bound**.
- **Backward is the largest phase**, about 1.3× the forward pass. The top operators are `convolution_backward` (2.4 s), `max_pool2d` (1.5 s), the convolution itself (0.9 s) and the ReLU backward (0.9 s).
- **The Adam step is small** (≈ 9 %), because there are only 20k parameters (Reddi §8.3.2: Adam keeps 3× the parameters in memory).
- **Wall time.** The total wall time with profiling at 0 workers (232 s) is much larger than the sum of the phases (22 s). The profiler records every tensor operation inside the per-image transforms, i.e. hundreds of thousands of extra events, so the shares above use the phase times, not the wall time. Task 3 measures the real epoch time without the profiler.

## 3. num_workers

Batch 128, 2 epochs each, persistent workers. Epoch 1 includes worker start-up; epoch 2 is the steady state.

| num_workers | epoch 1 (s) | epoch 2 (s) | steady samples/s |
|---:|---:|---:|---:|
| 0 | 22.0 | 21.8 | 2,528 |
| 1 | 17.7 | 11.6 | 4,731 |
| 2 | 18.2 | **8.7** | **6,349** |
| 4 | 27.2 | 10.1 | 5,440 |
| 8 | 42.0 | 9.9 | 5,534 |

![Workers](results/figures/task3_workers.png)

**The bottleneck:**

- **0 → 2 workers.** Throughput grows 2.5× (2,528 → 6,349 samples/s). Training was **data-bound**: the model waited for images.
- **At 2 workers** the data arrives faster than the model consumes it, so the bottleneck moves to **computation** (forward/backward, as in task 2).
- **4 and 8 workers are slower** (5,440 and 5,534). The extra processes compete with PyTorch's compute threads for the same 8 CPU threads, and context switching rises. This is the effect Reddi describes in §8.5.1: more workers help only up to a point.
- **Start-up cost on Windows.** Every worker is a new process that re-imports torch, so the first epoch with 8 workers takes 42 s versus 22 s without workers. For short runs many workers do not pay off.

All five runs reach exactly the same validation accuracy (88.16 %): the number of workers changes only the speed, not the result.

**num_workers = 2** is used in tasks 4–7.

## 4. Batch size

Adam lr 1e-3, 5 epochs, num_workers = 2. Each run is its own process, so the peak RSS belongs to that batch size alone. "Peak growth" is the peak RSS minus the RSS after the model and data were set up, i.e. batch tensors, activations and gradients.

| Batch | Steps / epoch | Throughput (samples/s) | Peak RSS (MB) | Peak growth (MB) | Test acc after 5 epochs |
|---:|---:|---:|---:|---:|---:|
| 32 | 1,719 | 3,318 | 459 | 49 | **90.51 %** |
| 64 | 860 | 4,428 | 458 | 49 | 89.59 % |
| 128 | 430 | 5,841 | 478 | 69 | 89.03 % |
| 256 | 215 | 6,136 | 509 | 99 | 88.66 % |
| 512 | 108 | **6,336** | 550 | 141 | 87.60 % |

![Batch size](results/figures/task4_batch_size.png)

- **Throughput grows** 1.9× from 32 to 512: fewer steps and larger, more efficient matrix operations. It flattens after 128, because the CPU is already fully busy.
- **Memory grows** roughly linearly with the batch above 64: activations and gradients are stored for every image in the batch. At 32 and 64 the growth hits a floor of about 49 MB, which is allocator and buffer overhead.
- **Accuracy falls** for large batches, from 90.5 % to 87.6 %. With the same lr and 5 epochs, batch 512 makes only 108 updates per epoch versus 1,719 for batch 32, i.e. 16× fewer steps. Reddi §8.7.4: large batches need a scaled learning rate or warmup.
- **The trade-off.** Larger batches are faster per sample and use more memory, but at a fixed epoch budget they learn less. Batch 128 is a reasonable middle ground.

The CPU has no device memory, so peak memory is the process RSS. On a GPU it would be `torch.cuda.max_memory_allocated()`.

## 5. Learning-rate schedules and optimizers

Equal budget: 10 epochs, batch 128, the same seed and data order. SGD + momentum 0.9 starts at lr 0.05, Adam at lr 1e-3.

| Optimizer | Scheduler | Final lr | Best val acc | Final val loss | Test acc |
|---|---|---:|---:|---:|---:|
| SGD + momentum | StepLR(4, ×0.1) | 5.0e-4 | 91.64 % | 0.2389 | 91.22 % |
| SGD + momentum | **CosineAnnealingLR** | 1.2e-3 | **91.68 %** | **0.2358** | **91.51 %** |
| SGD + momentum | ReduceLROnPlateau(×0.5, 1) | 2.5e-2 | 91.38 % | 0.2485 | 91.13 % |
| Adam | StepLR(4, ×0.1) | 1.0e-5 | 90.42 % | 0.2750 | 89.72 % |
| Adam | CosineAnnealingLR | 2.4e-5 | 90.76 % | 0.2635 | 90.28 % |
| Adam | ReduceLROnPlateau(×0.5, 1) | 1.0e-3 | 91.02 % | 0.2572 | 90.28 % |

![Schedules](results/figures/task5_schedules.png)

- **The best combination is SGD + momentum + cosine: 91.5 % test accuracy.** That is 2.2 pp better than Lab 3 (89.3 % after 5 epochs with plain Adam), with the same 20k-parameter model.
- **SGD + momentum beat Adam** with every schedule (91.1–91.5 % vs 89.7–90.3 %) under the same 10-epoch budget. Adam converges faster in the first epochs, but with a decaying lr SGD reaches a lower loss. SGD also stores only 2× the parameters for its state, versus 3× for Adam.
- **Cosine** gave the best result for SGD; for Adam it ties with ReduceLROnPlateau on test accuracy (90.28 %). It lowers the lr smoothly, so the last epochs make small, precise steps.
- **StepLR** for Adam cut the lr 100× by epoch 10 (to 1e-5), which is too early: learning almost stopped.
- **ReduceLROnPlateau** cuts the lr only when the validation loss stops falling. For Adam it never fired, so the final lr is still 1e-3. For SGD it fired once (0.05 → 0.025). It adapts to the data, but with 10 epochs it reacts late.

## 6. Gradient accumulation

Batch 64 × 4 accumulation steps versus a real batch of 256, Adam, 5 epochs:

- Each micro-batch loss is scaled by its share of the effective batch. Gradients add up over 4 micro-batches, and then `optimizer.step()` runs once.
- The data order is the same, so the 4 micro-batches contain exactly the images of the large batch.

| Epoch | Train loss 64×4 | Train loss 256 | Val acc 64×4 | Val acc 256 |
|---:|---:|---:|---:|---:|
| 1 | 0.62689 | 0.62689 | 84.72 % | 84.64 % |
| 3 | 0.33962 | 0.33962 | 87.78 % | 87.80 % |
| 5 | 0.28985 | 0.28984 | 89.16 % | 89.16 % |

![Accumulation](results/figures/task6_accumulation.png)

- **Behaviour is the same.** The train loss matches to 4–5 decimal places, the max validation-loss difference is 2.2e-4, and test accuracy is 88.65 % vs 88.66 %. The tiny difference is float rounding: four sums of 64 are added in a different order than one sum of 256.
- **Memory is lower:** peak RSS is 458 MB instead of 510 MB. Activations are stored for 64 images at a time, not 256 (Reddi §8.5.3).
- **The price is speed:** about 11 % fewer samples/s on average (5,242 vs 5,888), because 4 small forward/backward passes are less efficient than one large one.

## 7. Interrupting and resuming

The `resume_demo` run stops after epoch 3, and the process exits as if it had crashed. A new process continues it with `checkpoint.resume=true` up to epoch 6, and the result is compared with the same run trained without interruption.

| Epoch | | Train loss (uninterrupted) | Train loss (resumed) | Val acc (both) |
|---:|---|---:|---:|---:|
| 3 | before the crash | 0.308173 | 0.308173 | 89.00 % |
| 4 | after resume | 0.284700 | 0.284700 | 89.68 % |
| 6 | after resume | 0.250087 | 0.250087 | 90.06 % |

![Resume](results/figures/task7_resume.png)

**The curves continue without any jump, and the max difference from the uninterrupted run is exactly 0.** This works because three things are restored:

- the **optimizer state**: without the Adam moments, the first steps after resuming would behave like a fresh start and the loss would jump;
- the **scheduler**;
- the **shuffling generator** and RNG states: epoch 4 sees the same data order as in the uninterrupted run.

Both halves write to the same MLflow run (`751d0008…`), so the UI shows one continuous curve with the tag `interrupted_at_epoch = 3`.

## 8. Project proposal

Submitted separately.
