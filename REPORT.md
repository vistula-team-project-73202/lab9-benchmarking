# Lab 9 report

Fill this in from your own files in `results/`. Protocol: [PROTOCOL.md](PROTOCOL.md)

## 2. Latency
| p50 | p95 | p99 | first call |
|---|---|---|---|
| | | | |

![latency](results/latency.png)

Cold start: the first call was ___x the warm p50. Likely reasons: ___

## 3. Batch size
![batch](results/batch.png)

Throughput stops improving at batch ___ because ___

## 4. Threads
![threads](results/threads.png)

Compared with ideal speedup, ___ (batch 1 vs batch 128; physical vs logical cores)

## 5. Roofline
CPU: ___  Peak GFLOP/s: ___ (source: ___)  Peak GB/s: ___ (source: ___)

![roofline](results/roofline.png)

| Workload | Size | Achieved | % of peak | Class | Evidence |
|---|---|---|---|---|---|
| | | | | | |

## 6. Energy and carbon
| Run | Energy (kWh) | CO2eq (kg) | Per unit |
|---|---|---|---|
| Training | | | |
| Inference | | | |

These are estimates because: CodeCarbon may model CPU power instead of measuring it (my log says: ___),
RAM power is approximated, the grid carbon intensity is a country average, other processes use power too,
and manufacturing emissions, screen and charger losses are left out.

## 7. PyTorch vs ONNX Runtime
![compare](results/compare.png)

Mean p50 ± std: PyTorch ___, ONNX Runtime ___. Does the difference exceed run-to-run variation? ___

## Limitations
___
