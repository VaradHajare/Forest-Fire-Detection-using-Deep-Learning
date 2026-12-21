"""
Inference latency and model footprint benchmark across all 5 models.

Measures single-image inference latency (ms/image with TTA) on CPU and CUDA
(when available), parameter counts, and checkpoint file size on disk.

Usage:
    python src/benchmark.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))

from model import count_parameters, predict_proba
from predict import load_model


BENCHMARK_MODELS = [
    ("improved_cnn", "improved", "models/improved_cnn_best.pth"),
    ("baseline_cnn", "baseline", "models/baseline_cnn_best.pth"),
    ("resnet18_finetuned", "resnet18", "models/resnet18_finetuned_best.pth"),
    ("mobilenetv2_frozen", "mobilenetv2", "models/mobilenetv2_frozen_best.pth"),
    ("resnet18_frozen", "resnet18", "models/resnet18_frozen_best.pth"),
]


def measure_latency(model, device, image_size=224, warmup=5, runs=30):
    """Returns median and p95 single-image inference latency in milliseconds (with TTA)."""
    model = model.to(device).eval()
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = predict_proba(model, dummy, tta=True)
        if device.type == "cuda":
            torch.cuda.synchronize()

        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = predict_proba(model, dummy, tta=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    return float(np.median(times_ms)), float(np.percentile(times_ms, 95))


def main():
    has_cuda = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if has_cuda else None
    results = {
        "gpu_name": gpu_name,
        "models": {},
    }

    print(f"{'Model':<22} {'Size (MB)':<11} {'Params':<12} {'CPU ms':<10} {'GPU ms':<10}")
    print("-" * 68)

    for key, arch, ckpt_rel in BENCHMARK_MODELS:
        ckpt_path = Path(ckpt_rel)
        if not ckpt_path.exists():
            print(f"Skipping {key}: {ckpt_path} not found")
            continue

        model = load_model(str(ckpt_path), arch, device=torch.device("cpu"))
        image_size = getattr(model, "image_size", 224)
        _, total_params = count_parameters(model)
        size_mb = ckpt_path.stat().st_size / (1024 * 1024)

        cpu_med, cpu_p95 = measure_latency(model, torch.device("cpu"), image_size=image_size, warmup=3, runs=20)
        gpu_med, gpu_p95 = (None, None)
        if has_cuda:
            gpu_med, gpu_p95 = measure_latency(model, torch.device("cuda"), image_size=image_size, warmup=8, runs=40)

        results["models"][key] = {
            "arch": arch,
            "checkpoint_mb": round(size_mb, 2),
            "total_params": int(total_params),
            "cpu_median_ms": round(cpu_med, 2),
            "cpu_p95_ms": round(cpu_p95, 2),
            "gpu_median_ms": round(gpu_med, 2) if gpu_med is not None else None,
            "gpu_p95_ms": round(gpu_p95, 2) if gpu_p95 is not None else None,
        }

        gpu_str = f"{gpu_med:.2f}" if gpu_med is not None else "n/a"
        print(f"{key:<22} {size_mb:<11.2f} {total_params:<12,} {cpu_med:<10.2f} {gpu_str:<10}")

    out_path = Path("results/benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
