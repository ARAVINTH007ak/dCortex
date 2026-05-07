import time
import numpy as np
import torch


def benchmark_latency(model, tokenizer, texts, n: int = 200, max_len: int = 128) -> dict:
    model.eval()
    device = torch.device("cpu")
    model = model.to(device)

    sample = (texts * (n // len(texts) + 1))[:n]
    latencies = []

    with torch.no_grad():
        for text in sample:
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                padding="max_length",
                max_length=max_len,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            start = time.perf_counter()
            _ = model(**enc)
            latencies.append((time.perf_counter() - start) * 1000)

    return {
        "n_samples": n,
        "median_ms": float(np.median(latencies)),
        "p95_ms": float(np.percentile(latencies, 95)),
        "mean_ms": float(np.mean(latencies)),
        "min_ms": float(np.min(latencies)),
        "max_ms": float(np.max(latencies)),
    }
