"""Task 6: estimate energy and carbon of one training run and one inference run."""
import time

import torch
from codecarbon import OfflineEmissionsTracker

from common import RESULTS, THREADS, load_model, set_seed, test_batch, write_csv
from train import train

COUNTRY = "POL"  # ISO code of the country where you run this; it sets the grid carbon intensity
N_INFERENCES = 100_000  # one inference is far too short to measure, so measure many and divide


def measure(name, fn):
    tracker = OfflineEmissionsTracker(country_iso_code=COUNTRY, project_name=name,
                                      output_dir=str(RESULTS), measure_power_secs=1,
                                      log_level="warning")
    tracker.start()
    start = time.perf_counter()
    try:
        fn()
    finally:
        kg = tracker.stop()
    return {"run": name, "seconds": time.perf_counter() - start,
            "energy_kwh": tracker.final_emissions_data.energy_consumed, "co2eq_kg": kg}


set_seed()
torch.set_num_threads(THREADS)
model, x = load_model(), test_batch(1)


def infer():
    with torch.inference_mode():
        for _ in range(N_INFERENCES):
            model(x)


training = measure("training", train)
inference = measure("inference", infer)
for r, count in [(training, 1), (inference, N_INFERENCES)]:
    r["units"] = count
    r["kwh_per_unit"] = r["energy_kwh"] / count
    r["kg_per_unit"] = r["co2eq_kg"] / count
    print(r)
write_csv("energy.csv", [training, inference])
per_inf = inference["energy_kwh"] / N_INFERENCES
print(f"Training energy equals about {training['energy_kwh'] / per_inf:,.0f} single inferences.")
