# Task 2: profile of one training epoch (torch.profiler)

Batch 128, Adam, CPU. Phases are `record_function` regions in `train_epoch`; times are CPU time of each region summed over the epoch.

| num_workers | epoch wall (s) | data_loading | forward | backward | optimizer_step |
|---|---|---|---|---|---|
| 0 | 232.1 | 14.36 s (64.4 %) | 3.09 s (13.9 %) | 4.13 s (18.5 %) | 0.71 s (3.2 %) |
| 2 | 25.3 | 0.30 s (3.5 %) | 3.17 s (37.7 %) | 4.19 s (49.8 %) | 0.75 s (9.0 %) |

Most expensive operators (num_workers = 2, self CPU time):

| operator | self CPU (ms) | calls |
|---|---|---|
| aten::convolution_backward | 2385 | 860 |
| aten::max_pool2d_with_indices | 1532 | 860 |
| aten::mkldnn_convolution | 945 | 860 |
| aten::threshold_backward | 911 | 860 |
| aten::clamp_min | 211 | 860 |
| Optimizer.step#Adam.step | 202 | 430 |
| enumerate(DataLoader)#_MultiProcessingDataLoaderIter.__next__ | 187 | 431 |
| aten::max_pool2d_with_indices_backward | 165 | 860 |
| aten::mm | 163 | 860 |
| aten::addmm | 148 | 430 |
