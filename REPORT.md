# Lab 9 report

Protocol: [PROTOCOL.md](PROTOCOL.md). Machine: MacBook with Apple M3 (4 performance + 4 efficiency cores), 8 GB RAM, on mains power, Low Power Mode off.

## 2. Single-sample latency

| p50 | p95 | p99 | mean ± std | first call |
|---|---|---|---|---|
| 0.180 ms | 0.203 ms | 0.211 ms | 0.179 ± 0.017 ms | 14.9 ms |

![latency](results/latency.png)

**Cold start:** the first call was about 83 times the warm p50. A likely reason is one-time setup, such as memory allocation and preparing the computation. I did not test these causes separately.

An earlier run was made on battery by mistake. It broke the protocol, so it was discarded.

## 3. Batch size

![batch](results/batch.png)

Throughput stops improving (reaches within 5 % of the best) at **batch size 32**. Larger batches probably share fixed overhead until the processor or memory becomes the limit.

## 4. Thread count

| Threads | Speedup, batch 1 | Speedup, batch 128 | Ideal |
|---|---|---|---|
| 1 | 1.00 | 1.00 | 1 |
| 2 | 1.26 | 1.82 | 2 |
| 4 | 1.19 | 3.06 | 4 |
| 8 | 1.06 | 3.46 | 8 |

![threads](results/threads.png)

A single image is too little work to split well, so coordination cost likely cancels the gain. Batch 128 scales better. Going from 4 to 8 threads adds little, probably because the extra threads run on the slower efficiency cores.

## 5. Roofline

Peak memory bandwidth: **100 GB/s**, the theoretical figure for the base M3 (source: https://arxiv.org/pdf/2502.05317v2).

Peak compute: **694 GFLOP/s, my own estimate**, not a published Apple figure: 4 × 4.05 GHz × 32 + 4 × 2.75 GHz × 16. Clock speeds are from https://lowendmac.com/1234/apple-silicon-m3-chip-specs/. The FLOPs per cycle are assumptions.

![roofline](results/roofline.png)

Note: in the line labelled "published roofline", the compute peak (694 GFLOP/s) is an estimate. Overlapping add values are listed in the table below.

| Matrix size | GFLOP/s | % of estimate | Class |
|---|---|---|---|
| 128 | 923 | 133 % | compute-bound |
| 256 | 1286 | 185 % | compute-bound |
| 512 | 1619 | 233 % | compute-bound |
| 1024 | 1566 | 226 % | compute-bound |
| 2048 | 1515 | 218 % | compute-bound |

| Add, elements | GB/s | % of bandwidth | Class |
|---|---|---|---|
| 16,384 | 94 | 94 % | memory-bound |
| 131,072 | 50 | 50 % | memory-bound |
| 1,048,576 | 211 | 211 % | memory-bound |
| 8,388,608 | 85 | 85 % | memory-bound |
| 33,554,432 | 86 | 86 % | memory-bound |

Matrix multiplication does much arithmetic per byte and uses little bandwidth (about 4 % at size 2048). Element-wise add does 1/12 FLOP per byte and at large sizes runs close to the bandwidth limit.

Results above 100 % show the reference figure is not a true ceiling for that case. For matrix multiplication, PyTorch is probably using Apple's matrix unit, which my estimate leaves out. The 211 % add result is probably served from cache.

## 6. Energy and carbon (CodeCarbon)

| Run | Time | Energy | CO2eq |
|---|---|---|---|
| Training, 3 epochs | 22.2 s | 0.132 Wh | 0.078 g |
| Inference, 100,000 images | 15.6 s | 0.059 Wh | 0.035 g |

One inference is about 2.1 mJ. Training used as much energy as about 224,000 inferences.

These are **estimates**: CodeCarbon found no direct CPU power tracking and used CPU load; it could not count physical CPUs and assumed 1; carbon uses an average figure for Poland; manufacturing emissions are excluded and nothing was measured at the wall socket.

## 7. PyTorch vs ONNX Runtime

5 fresh-process runs each, alternating order, same thread count.

| Runtime | p50, mean ± std | Range of run p50s |
|---|---|---|
| PyTorch | 0.165 ± 0.004 ms | 0.162–0.171 ms |
| ONNX Runtime | 0.056 ± 0.010 ms | 0.047–0.068 ms |

![compare](results/compare.png)

ONNX Runtime was about **2.97 times faster** at p50. The ranges do not overlap, so the difference **exceeds run-to-run variation**. This applies to this model, machine and single-image input only.

## Limitations

- One machine and one session; background processes, temperature and core scheduling can change results. PyTorch p50 was 0.180 ms in task 2 and 0.165 ms in task 7.
- With 100 repetitions, p99 rests on the slowest one or two calls.
- The compute peak is an estimate, and explanations marked "probably" or "likely" were not tested.
