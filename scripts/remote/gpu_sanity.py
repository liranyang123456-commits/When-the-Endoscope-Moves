"""GPU sanity check — run on the server after torch is installed.

Reports: CUDA availability, device name/capability, matmul TFLOPS (fp16/bf16,
with and without TF32), quick H2D/D2H bandwidth, and a short training-style
step (conv fwd/bwd) to confirm end-to-end usability.

Usage: /data/egomotion/venv/bin/python /data/egomotion/code/scripts/remote/gpu_sanity.py
"""

from __future__ import annotations

import time

import torch


def bench_matmul(dtype: str, n: int = 8192, iters: int = 10) -> float:
    a = torch.randn(n, n, device="cuda", dtype=getattr(torch, dtype))
    b = torch.randn(n, n, device="cuda", dtype=getattr(torch, dtype))
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    return 2 * n**3 / dt / 1e12  # TFLOPS


def bench_h2d(n_bytes: int = 1 << 30) -> float:
    x = torch.empty(n_bytes, dtype=torch.uint8, device="cuda")
    h = torch.empty(n_bytes, dtype=torch.uint8, device="cpu", pin_memory=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    x.copy_(h)
    torch.cuda.synchronize()
    return n_bytes / (time.perf_counter() - t0) / 1e9  # GB/s


def bench_conv_step() -> float:
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 64, 3, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(64, 128, 3, stride=2, padding=1), torch.nn.ReLU(),
        torch.nn.Conv2d(128, 128, 3, padding=1), torch.nn.ReLU(),
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
        torch.nn.Linear(128, 10)).cuda()
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    x = torch.randn(64, 3, 224, 224, device="cuda")
    for _ in range(3):
        opt.zero_grad(); loss = model(x).square().mean(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        opt.zero_grad(); loss = model(x).square().mean(); loss.backward(); opt.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / 10 * 1000  # ms per step


def main() -> None:
    print("torch", torch.__version__, "| cuda available:", torch.cuda.is_available())
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available!")
    p = torch.cuda.get_device_properties(0)
    print(f"device: {p.name} | sm_{p.major}{p.minor} | {p.total_memory/1e9:.1f} GB | "
          f"{p.multi_processor_count} SMs")
    torch.backends.cuda.matmul.allow_tf32 = False
    print(f"matmul fp32 (no tf32): {bench_matmul('float32'):.1f} TFLOPS")
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"matmul fp32 (tf32):    {bench_matmul('float32'):.1f} TFLOPS")
    print(f"matmul bf16:           {bench_matmul('bfloat16'):.1f} TFLOPS")
    print(f"host->device copy:     {bench_h2d():.1f} GB/s")
    print(f"conv train step (b64): {bench_conv_step():.1f} ms")
    print("GPU sanity OK")


if __name__ == "__main__":
    main()
