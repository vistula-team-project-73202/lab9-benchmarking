# Lab 9: Benchmarking and acceleration concepts

CPU benchmarks of a Fashion-MNIST CNN. See [PROTOCOL.md](PROTOCOL.md) and [REPORT.md](REPORT.md).

## Setup
Python 3.11 or 3.12 recommended.

    pip install -r requirements.txt

## Run order

    python train.py      # once; downloads data, saves the model
    python latency.py    # task 2
    python batch.py      # task 3
    python threads.py    # task 4
    python roofline.py --peak-gflops X --peak-gbs Y    # task 5
    python energy.py     # task 6 (trains again while measuring)
    python compare.py    # task 7

## Looking up your CPU peak (task 5)
Peak FP32 GFLOP/s = physical cores x clock (GHz) x FLOPs per cycle per core.
FLOPs per cycle is typically 32 with AVX2 and two FMA units, or 64 with AVX-512 and two FMA units.
It differs on other chips (including Apple and ARM), so check your own CPU's specification.
Use the all-core clock if you can find it; max turbo overstates the peak.
On hybrid CPUs (P-cores and E-cores) calculate each core type and add them.
Peak GB/s is "max memory bandwidth" on the vendor's specification page. Cite both sources.

The roofline uses main-memory bandwidth. Small arrays fit in cache and can exceed it, so base the
main classification on the largest sizes and explain the drop as size grows.
