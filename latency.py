"""Task 2: single-sample latency, percentiles, histogram, cold start."""
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (RESULTS, THREADS, load_model, save_system_info, set_seed, test_batch,
                    time_fn, write_csv)

set_seed()
torch.set_num_threads(THREADS)
save_system_info()
model, x = load_model(), test_batch(1)

with torch.inference_mode():
    # Cold start: the very first calls in this process, BEFORE any warm-up.
    cold = []
    for _ in range(20):
        start = time.perf_counter_ns()
        model(x)
        cold.append((time.perf_counter_ns() - start) / 1e6)
    ms = time_fn(lambda: model(x)) * 1000

p50, p95, p99 = np.percentile(ms, [50, 95, 99])
stats = {"p50_ms": p50, "p95_ms": p95, "p99_ms": p99, "mean_ms": ms.mean(), "std_ms": ms.std(ddof=1),
         "first_call_ms": cold[0], "first_call_over_p50": cold[0] / p50,
         "throughput_samples_per_s": len(ms) / (ms.sum() / 1000)}
write_csv("latency_summary.csv", [stats])
write_csv("latency_raw.csv", [{"rep": i, "ms": t} for i, t in enumerate(ms)])
for k, v in stats.items():
    print(f"{k:28s} {v:.4f}")

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
a.hist(ms, bins=30)
for value, name, colour in [(p50, "p50", "green"), (p95, "p95", "orange"), (p99, "p99", "red")]:
    a.axvline(value, color=colour, linestyle="--", label=f"{name} = {value:.3f} ms")
a.set(title="Single-sample latency (after warm-up)", xlabel="ms", ylabel="count")
a.legend()
b.plot(range(1, 21), cold, marker="o")
b.axhline(p50, linestyle="--", color="green", label="warm p50")
b.set(title="Cold start: first 20 calls", xlabel="call number", ylabel="ms")
b.legend()
fig.tight_layout()
fig.savefig(RESULTS / "latency.png", dpi=150)
