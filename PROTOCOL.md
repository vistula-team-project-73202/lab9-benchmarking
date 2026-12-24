# Benchmark protocol (commit this BEFORE measuring)

Author: Tinashe Khumalo   Date: 24/12/26

Check these headings against the Ch. 12.4 checklist in your textbook and adjust the wording.

| Component | Decision |
|---|---|
| Problem | Single-sample CPU inference, Fashion-MNIST image classification |
| Dataset | Fashion-MNIST; inputs are the first test images, scaled to [0, 1] |
| Model | CNN: 2 conv layers (32, 64 filters) + 2 linear layers; FP32; 3 training epochs, Adam 1e-3, batch 64 |
| Metrics | Latency p50, p95, p99 (ms); throughput (samples/s) |
| Harness | `time.perf_counter_ns`, garbage collector off, `torch.inference_mode`; data loading not timed |
| Run rules | Seed 42; 10 warm-up calls; 100 timed repetitions; threads = physical cores (except thread test) |
| System | My laptop; details recorded in `results/system.json` |
| Conditions | Plugged in; other apps closed; power mode: normal (Low Power Mode off); no use of the laptop during runs |
| Cold start | First 20 calls of a fresh process, recorded separately from the warm results |
| Batch rule | Throughput "stops improving" at the smallest batch size reaching 95 % of the best measured throughput |
| Runtime comparison | 5 fresh-process runs per runtime, alternating order, same threads; a difference counts only if the ranges of run p50s do not overlap |
| Known limits | One machine; OS noise, thermal throttling, turbo clocks; with 100 reps p99 rests on the slowest one or two calls |
