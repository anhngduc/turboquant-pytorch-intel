import torch
import time
import os

def benchmark():
    device = "cpu"
    # In some environments, torch might be installed but not discoverable by standard means
    # or it might be Intel XPU torch.
    try:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch, 'xpu') and torch.xpu.is_available():
            device = "xpu"
    except:
        pass

    print(f"Using device: {device}")

    n_levels = 16 # 4 bits
    centroids = torch.sort(torch.randn(n_levels, device=device))[0]
    boundaries = (centroids[:-1] + centroids[1:]) / 2

    # Use a large enough tensor to see the difference
    x = torch.randn(1024, 1024, device=device) # 1M elements

    # Original method
    def quantize_orig(x, centroids):
        diffs = (x.unsqueeze(-1) - centroids.to(x.device))
        return diffs.abs().argmin(dim=-1)

    # Optimized method
    def quantize_opt(x, boundaries):
        return torch.bucketize(x, boundaries.to(x.device))

    # Warmup
    for _ in range(10):
        _ = quantize_orig(x, centroids)
        _ = quantize_opt(x, boundaries)

    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "xpu" and hasattr(torch.xpu, 'synchronize'):
        torch.xpu.synchronize()

    n_iters = 100
    start = time.perf_counter()
    for _ in range(n_iters):
        _ = quantize_orig(x, centroids)
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "xpu" and hasattr(torch.xpu, 'synchronize'):
        torch.xpu.synchronize()
    end = time.perf_counter()
    orig_time = (end - start) / n_iters * 1000
    print(f"Original: {orig_time:.4f} ms")

    start = time.perf_counter()
    for _ in range(n_iters):
        _ = quantize_opt(x, boundaries)
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "xpu" and hasattr(torch.xpu, 'synchronize'):
        torch.xpu.synchronize()
    end = time.perf_counter()
    opt_time = (end - start) / n_iters * 1000
    print(f"Optimized: {opt_time:.4f} ms")
    print(f"Speedup: {orig_time / opt_time:.2f}x")

if __name__ == "__main__":
    try:
        import torch
        benchmark()
    except ImportError:
        print("TORCH_NOT_FOUND")
