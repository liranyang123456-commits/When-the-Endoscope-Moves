"""Table III latency benchmark (2026-12-26): all five encoders in one session on one A100.

Usage: python scripts/bench_latency_v6.py results/s4/bench_latency_cl.json
"""
# Latency as used at inference (channels_last model and input, cudnn.benchmark via rn50_official), bf16, 448^2.
# bs1: 20 warm-up, 5x100 timed -> median; bs32: 5 warm-up, 3x25 timed -> median. One session for all encoders.
import sys, time, json, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import official_v6 as o
cl = torch.channels_last; print("cudnn.benchmark", torch.backends.cudnn.benchmark, flush=True); out = {}
def timed(net, x, warm, reps, n):
    for _ in range(warm): net(x)
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        for _ in range(n): net(x)
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) / (n * x.shape[0]) * 1000)
    return round(sorted(ts)[len(ts) // 2], 3)
for bb in ("resnet50", "convnext_tiny", "swin_t", "timm:convnext_base", "timm:swin_base_patch4_window7_224"):
    net = o.make_net(bb, None).cuda().eval().to(memory_format=cl)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        r = {"params_M": round(sum(p.numel() for p in net.parameters()) / 1e6, 2),
             "lat_ms_med": timed(net, torch.randn(1, 3, 448, 448, device="cuda").contiguous(memory_format=cl), 20, 5, 100),
             "lat32_ms_med": timed(net, torch.randn(32, 3, 448, 448, device="cuda").contiguous(memory_format=cl), 5, 3, 25)}
    out[bb] = r; print(bb, r, flush=True); del net; torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "bench_latency_cl.json", "w"), indent=1)
