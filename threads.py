"""Task 4: speedup against CPU thread count."""
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import RESULTS, load_model, set_seed, test_batch, time_fn, write_csv

set_seed()
model, data = load_model(), test_batch(128)
counts = sorted({n for n in [1, 2, 4, 8, os.cpu_count()] if n <= os.cpu_count()})
rows = []
with torch.inference_mode():
    for bs in [1, 128]:  # 1 = protocol workload; 128 = larger workload for comparison
        x, base = data[:bs], None
        for n in counts:
            torch.set_num_threads(n)
            t = np.median(time_fn(lambda: model(x)))
            base = base or t
            rows.append({"batch": bs, "threads": n, "p50_ms": t * 1000, "speedup": base / t,
                         "efficiency": base / t / n})
            print(rows[-1])
write_csv("threads.csv", rows)

for bs in [1, 128]:
    plt.plot(counts, [r["speedup"] for r in rows if r["batch"] == bs], marker="o", label=f"batch {bs}")
plt.plot(counts, counts, "k--", label="ideal linear")
plt.xlabel("threads")
plt.ylabel("speedup over 1 thread")
plt.title("Thread scaling")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "threads.png", dpi=150)
