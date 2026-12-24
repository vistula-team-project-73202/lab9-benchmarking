"""Task 3: throughput against batch size."""
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import RESULTS, THREADS, load_model, set_seed, test_batch, time_fn, write_csv

PLATEAU = 0.95  # protocol rule: plateau = smallest batch reaching 95 % of the best throughput
set_seed()
torch.set_num_threads(THREADS)
model, data = load_model(), test_batch(128)
rows = []
with torch.inference_mode():
    for bs in [1, 2, 4, 8, 16, 32, 64, 128]:
        x = data[:bs]
        t = time_fn(lambda: model(x))
        rows.append({"batch": bs, "p50_ms": np.median(t) * 1000,
                     "p95_ms": np.percentile(t, 95) * 1000,
                     "throughput": bs / np.median(t)})
        print(rows[-1])
write_csv("batch.csv", rows)

best = max(r["throughput"] for r in rows)
stop = next(r["batch"] for r in rows if r["throughput"] >= PLATEAU * best)
print(f"Throughput stops improving (within 5 % of the best) at batch size {stop}")

plt.plot([r["batch"] for r in rows], [r["throughput"] for r in rows], marker="o")
plt.axvline(stop, linestyle="--", color="grey", label=f"plateau from batch {stop}")
plt.legend()
plt.xscale("log", base=2)
plt.xlabel("batch size")
plt.ylabel("samples / s")
plt.title("Throughput against batch size")
plt.tight_layout()
plt.savefig(RESULTS / "batch.png", dpi=150)
