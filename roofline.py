"""Task 5: roofline-style experiment.

Run:  python roofline.py --peak-gflops <value> --peak-gbs <value>
Look both values up for YOUR CPU (see README). Without them you only get measurements.
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import RESULTS, THREADS, set_seed, time_fn, write_csv

parser = argparse.ArgumentParser()
parser.add_argument("--peak-gflops", type=float, help="published FP32 peak of your CPU, GFLOP/s")
parser.add_argument("--peak-gbs", type=float, help="published peak memory bandwidth, GB/s")
args = parser.parse_args()

set_seed()
torch.set_num_threads(THREADS)
rows = []

for n in [128, 256, 512, 1024, 2048]:
    a, b = torch.rand(n, n), torch.rand(n, n)
    c = torch.empty(n, n)
    t = np.median(time_fn(lambda: torch.mm(a, b, out=c)))
    flops, nbytes = 2 * n**3, 3 * 4 * n * n
    rows.append({"workload": "matmul", "size": n, "median_s": t, "gflops": flops / t / 1e9,
                 "gbs": nbytes / t / 1e9, "intensity_flop_per_byte": flops / nbytes})

for exp in [14, 17, 20, 23, 25]:  # from in-cache (small) to main memory (large)
    N = 2**exp
    a, b = torch.rand(N), torch.rand(N)
    c = torch.empty(N)
    t = np.median(time_fn(lambda: torch.add(a, b, out=c)))
    rows.append({"workload": "add", "size": N, "median_s": t, "gflops": N / t / 1e9,
                 "gbs": 3 * 4 * N / t / 1e9, "intensity_flop_per_byte": 1 / 12})

peaks = args.peak_gflops and args.peak_gbs
ridge = args.peak_gflops / args.peak_gbs if peaks else None
for r in rows:
    if peaks:
        r["percent_of_peak_flops"] = 100 * r["gflops"] / args.peak_gflops
        r["percent_of_peak_bw"] = 100 * r["gbs"] / args.peak_gbs
        r["class"] = "memory-bound" if r["intensity_flop_per_byte"] < ridge else "compute-bound"
    print(r)
write_csv("roofline.csv", rows)

if not peaks:
    print("\nRe-run with --peak-gflops and --peak-gbs to classify and plot the roofline.")
    raise SystemExit

x = np.logspace(-2, 3, 200)
plt.loglog(x, np.minimum(args.peak_gflops, x * args.peak_gbs), "k", label="published roofline")
plt.axvline(ridge, linestyle=":", color="grey", label=f"ridge = {ridge:.1f} FLOP/byte")
for name, marker in [("matmul", "o"), ("add", "s")]:
    pts = [r for r in rows if r["workload"] == name]
    plt.loglog([r["intensity_flop_per_byte"] for r in pts], [r["gflops"] for r in pts],
               marker, label=name)
    for r in pts:
        plt.annotate(str(r["size"]), (r["intensity_flop_per_byte"], r["gflops"]), fontsize=6)
plt.xlabel("arithmetic intensity (FLOP/byte)")
plt.ylabel("GFLOP/s")
plt.title("Roofline")
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS / "roofline.png", dpi=150)
