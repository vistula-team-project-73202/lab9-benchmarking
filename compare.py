"""Task 7: PyTorch vs ONNX Runtime, same protocol, repeated runs in fresh processes."""
import json
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import MODELS, RESULTS, THREADS, load_model, set_seed, test_batch, time_fn, write_csv

RUNS = 5
BACKENDS = ["pytorch", "onnxruntime"]


def make_runner(backend, x):
    if backend == "pytorch":
        torch.set_num_threads(THREADS)
        model = load_model()

        def run():
            with torch.inference_mode():
                return model(x).numpy()
        return run
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(MODELS / "cnn.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    feed = {"x": x.numpy()}
    return lambda: session.run(None, feed)[0]


def worker(backend):
    set_seed()
    run = make_runner(backend, test_batch(1))
    ms = time_fn(run) * 1000
    p50, p95, p99 = np.percentile(ms, [50, 95, 99])
    print(json.dumps({"backend": backend, "p50_ms": p50, "p95_ms": p95, "p99_ms": p99,
                      "throughput": 1000 / ms.mean()}))


def main():
    x = test_batch(32)
    outputs = [make_runner(b, x)() for b in BACKENDS]
    if not np.allclose(*outputs, atol=1e-4):
        raise SystemExit("Outputs differ: re-run train.py so cnn.pt and cnn.onnx match.")

    rows = []
    for i in range(RUNS):
        for backend in (BACKENDS if i % 2 == 0 else BACKENDS[::-1]):  # alternate the order
            out = subprocess.run([sys.executable, __file__, backend], capture_output=True,
                                 text=True, check=True).stdout
            rows.append({"run": i + 1, **json.loads(out.strip().splitlines()[-1])})
            print(rows[-1])
    write_csv("compare_runs.csv", rows)

    values = {b: np.array([r["p50_ms"] for r in rows if r["backend"] == b]) for b in BACKENDS}
    for b, v in values.items():
        print(f"{b:12s} p50 = {v.mean():.4f} +/- {v.std(ddof=1):.4f} ms  (range {v.min():.4f}-{v.max():.4f})")
    pt, ox = values["pytorch"], values["onnxruntime"]
    separated = pt.max() < ox.min() or ox.max() < pt.min()
    verdict = ("The difference EXCEEDS run-to-run variation (run ranges do not overlap)."
               if separated else
               "The difference does NOT clearly exceed run-to-run variation (run ranges overlap).")
    print(f"PyTorch / ONNX Runtime p50 ratio: {pt.mean() / ox.mean():.2f}\n{verdict}")
    (RESULTS / "compare_verdict.txt").write_text(verdict + "\n")

    plt.boxplot([pt, ox])
    plt.xticks([1, 2], BACKENDS)
    plt.ylabel("p50 latency per run (ms)")
    plt.title(f"Run-to-run variation, {RUNS} runs each")
    plt.tight_layout()
    plt.savefig(RESULTS / "compare.png", dpi=150)


if __name__ == "__main__":
    worker(sys.argv[1]) if len(sys.argv) > 1 else main()
