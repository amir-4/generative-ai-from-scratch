import time
import statistics

import torch
import pandas as pd

from attention_engine.torch_engine import (
    AttentionEngine
)


def synchronize(device):

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def benchmark(
    model,
    X,
    backend,
    warmup=5,
    repeats=20
):

    model.eval()

    device = X.device

    with torch.inference_mode():

        # Warm-up
        for _ in range(warmup):

            output = model(
                X,
                backend=backend,
                causal=True
            )

            del output

        synchronize(device)

        if device.type == "cuda":

            baseline_memory = (
                torch.cuda.memory_allocated(device)
            )

            torch.cuda.reset_peak_memory_stats(
                device
            )

        times = []

        for _ in range(repeats):

            synchronize(device)

            start = time.perf_counter()

            output = model(
                X,
                backend=backend,
                causal=True
            )

            synchronize(device)

            elapsed = (
                time.perf_counter() - start
            )

            times.append(elapsed * 1000)

            del output

        peak_extra_mib = None

        if device.type == "cuda":

            peak_extra_mib = (
                torch.cuda.max_memory_allocated(device)
                - baseline_memory
            ) / (1024 ** 2)

    ordered = sorted(times)

    return {
        "backend": backend,
        "median_ms": statistics.median(times),
        "mean_ms": statistics.mean(times),
        "p95_ms": ordered[
            min(
                len(ordered) - 1,
                int(0.95 * len(ordered))
            )
        ],
        "peak_extra_mib": peak_extra_mib
    }

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

model = AttentionEngine(
    d_model=256,
    num_heads=8,
    use_rope=True,
    dropout=0.0
).to(device)

lengths = [64, 128, 256, 512, 1024]

results = []

for T in lengths:

    X = torch.randn(
        1, T, 256,
        device=device
    )

    for backend in ["manual", "sdpa"]:

        result = benchmark(
            model,
            X,
            backend
        )

        result["sequence_length"] = T

        results.append(result)

df = pd.DataFrame(results)

print(df)

df.to_csv(
    "attention_benchmark.csv",
    index=False
)

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

for name, group in df.groupby("backend"):

    plt.plot(
        group["sequence_length"],
        group["median_ms"],
        marker="o",
        label=name
    )

plt.xlabel("Sequence length")
plt.ylabel("Median latency (ms)")
plt.title("Manual vs SDPA Attention")

plt.legend()
plt.grid(alpha=0.2)

plt.show()

memory_df = df.dropna(
    subset=["peak_extra_mib"]
)

if not memory_df.empty:

    plt.figure(figsize=(10, 5))

    for name, group in memory_df.groupby(
        "backend"
    ):

        plt.plot(
            group["sequence_length"],
            group["peak_extra_mib"],
            marker="o",
            label=name
        )

    plt.xlabel("Sequence length")
    plt.ylabel("Peak extra allocated memory (MiB)")
    plt.title("Attention Memory Benchmark")

    plt.legend()
    plt.grid(alpha=0.2)

    plt.show()