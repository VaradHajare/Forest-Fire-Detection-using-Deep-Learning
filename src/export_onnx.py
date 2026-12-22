"""
ONNX export and INT8 dynamic quantization benchmark for edge deployment.

Exports trained PyTorch models to ONNX FP32, creates dynamically quantized INT8
variants with onnxruntime, checks test-set accuracy parity, and benchmarks CPU
latency (ms/image) and disk footprint across PyTorch FP32, ONNX FP32, and ONNX INT8.

Usage:
    python src/export_onnx.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from onnxruntime.quantization import QuantType, quantize_dynamic

sys.path.insert(0, str(Path(__file__).parent))

from dataset import get_transforms
from predict import load_model


EXPORT_MODELS = [
    ("baseline_cnn", "baseline", "models/baseline_cnn_best.pth"),
    ("improved_cnn", "improved", "models/improved_cnn_best.pth"),
    ("mobilenetv2_frozen", "mobilenetv2", "models/mobilenetv2_frozen_best.pth"),
    ("resnet18_finetuned", "resnet18", "models/resnet18_finetuned_best.pth"),
]


class CalibratedWrapper(torch.nn.Module):
    """Bakes scalar temperature scaling directly into exported ONNX logits."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.temperature = float(getattr(model, "temperature", 1.0))

    def forward(self, x):
        return self.model(x) / self.temperature


def benchmark_torch_cpu(model, image_size=224, warmup=4, runs=20):
    dummy = torch.randn(1, 3, image_size, image_size)
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy)
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model(dummy)
            times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times))


def benchmark_ort_cpu(onnx_path: Path, image_size=224, warmup=4, runs=25):
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, image_size, image_size).astype(np.float32)
    for _ in range(warmup):
        _ = sess.run(None, {in_name: dummy})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {in_name: dummy})
        times.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times)), sess


def evaluate_ort_accuracy(sess, test_tensors, y_true):
    in_name = sess.get_inputs()[0].name
    preds = []
    for i in range(0, len(test_tensors), 32):
        batch = test_tensors[i:i + 32]
        logits = sess.run(None, {in_name: batch})[0]
        preds.extend(np.argmax(logits, axis=1).tolist())
    return float(np.mean(np.array(preds) == y_true))


def load_test_arrays(test_dir=Path("data/test"), image_size=224):
    transform = get_transforms("test", image_size)
    xs, ys = [], []
    for label_idx, cls_name in enumerate(["fire", "nofire"]):
        for p in sorted((test_dir / cls_name).glob("*")):
            img = Image.open(p).convert("RGB")
            xs.append(transform(img).numpy())
            ys.append(label_idx)
    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)


def main():
    out_dir = Path("models/onnx")
    out_dir.mkdir(parents=True, exist_ok=True)

    test_arrays, y_true = load_test_arrays()
    results = {"n_test": int(len(y_true)), "models": {}}

    print(f"{'Model':<20} {'PT ms':<8} {'ONNX ms':<9} {'INT8 ms':<9} {'FP32 MB':<9} {'INT8 MB':<9} {'FP32 Acc':<9} {'INT8 Acc':<9}")
    print("-" * 88)

    for key, arch, ckpt_rel in EXPORT_MODELS:
        ckpt_path = Path(ckpt_rel)
        if not ckpt_path.exists():
            print(f"Skipping {key}: {ckpt_path} not found")
            continue

        model = load_model(str(ckpt_path), arch, device=torch.device("cpu"))
        image_size = getattr(model, "image_size", 224)
        wrapped = CalibratedWrapper(model).eval()

        fp32_path = out_dir / f"{key}.onnx"
        int8_path = out_dir / f"{key}_int8.onnx"

        dummy = torch.randn(1, 3, image_size, image_size)
        torch.onnx.export(
            wrapped,
            dummy,
            str(fp32_path),
            export_params=True,
            opset_version=17,
            dynamo=False,
            input_names=["input"],
            output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        )

        # Quantize Linear / Conv weights dynamically where supported by CPU ORT
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QUInt8,
        )

        pt_ms = benchmark_torch_cpu(wrapped, image_size=image_size)
        onnx_ms, sess_fp32 = benchmark_ort_cpu(fp32_path, image_size=image_size)
        int8_ms, sess_int8 = benchmark_ort_cpu(int8_path, image_size=image_size)

        fp32_acc = evaluate_ort_accuracy(sess_fp32, test_arrays, y_true)
        int8_acc = evaluate_ort_accuracy(sess_int8, test_arrays, y_true)

        fp32_mb = fp32_path.stat().st_size / (1024 * 1024)
        int8_mb = int8_path.stat().st_size / (1024 * 1024)

        results["models"][key] = {
            "pytorch_cpu_ms": round(pt_ms, 2),
            "onnx_fp32_cpu_ms": round(onnx_ms, 2),
            "onnx_int8_cpu_ms": round(int8_ms, 2),
            "speedup_vs_pytorch": round(pt_ms / onnx_ms, 2) if onnx_ms > 0 else None,
            "onnx_fp32_mb": round(fp32_mb, 2),
            "onnx_int8_mb": round(int8_mb, 2),
            "onnx_fp32_acc": round(fp32_acc, 4),
            "onnx_int8_acc": round(int8_acc, 4),
        }

        print(
            f"{key:<20} {pt_ms:<8.1f} {onnx_ms:<9.1f} {int8_ms:<9.1f} "
            f"{fp32_mb:<9.2f} {int8_mb:<9.2f} {fp32_acc:<9.4f} {int8_acc:<9.4f}"
        )

    out_json = Path("results/onnx_benchmark.json")
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved ONNX benchmark to {out_json}")


if __name__ == "__main__":
    main()
