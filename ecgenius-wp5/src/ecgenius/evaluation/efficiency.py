"""Parameter count, size, FLOPs, latency and peak memory for any nn.Module on a fixed input shape."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode


def measure_efficiency(model: torch.nn.Module, input_shape=(1, 12, 5000), device="cpu", warmup=20, runs=100,
                       threads: int | None = None, fn=None) -> dict:
    """`fn(model, x)` defaults to model(x). Latency = median/p95 ms per call (batch = input_shape[0])."""
    fn = fn or (lambda m, x: m(x))
    dev = torch.device(device)
    was_training = model.training
    model.eval().to(dev)
    if threads is not None:
        torch.set_num_threads(threads)
    x = torch.randn(*input_shape, device=dev)
    params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1e6
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        fn(model, x)
    flops = fc.get_total_flops()
    lat = []
    sync = (lambda: torch.cuda.synchronize()) if dev.type == "cuda" else (lambda: None)  # noqa: E731
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for i in range(warmup + runs):
            sync(); t = time.perf_counter(); fn(model, x); sync()
            if i >= warmup:
                lat.append((time.perf_counter() - t) * 1e3)
    model.train(was_training)
    return {"params": params, "fp32_size_mb": size_mb, "flops_per_call": int(flops), "macs_approx": int(flops // 2),
            "latency_ms_median": float(np.median(lat)), "latency_ms_p95": float(np.percentile(lat, 95)),
            "peak_gpu_mem_mb": torch.cuda.max_memory_allocated() / 1e6 if dev.type == "cuda" else None,
            "device": str(dev), "torch_threads": torch.get_num_threads(), "input_shape": list(input_shape),
            "warmup": warmup, "runs": runs}
