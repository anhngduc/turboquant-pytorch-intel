# Performance Optimization Rationale: Lloyd-Max Quantization with `torch.bucketize`

## Problem Statement
The current implementation of scalar quantization in TurboQuant uses an inefficient approach to find the nearest centroid for each coordinate:

```python
diffs = (x.unsqueeze(-1) - self.centroids.to(x.device))  # (..., n_levels)
return diffs.abs().argmin(dim=-1)
```

This approach has two main inefficiencies:
1. **Memory Overhead**: It creates a temporary tensor `diffs` of shape `(..., n_levels)`. If the input `x` has $M$ elements and we are using $b$ bits ($n\_levels = 2^b$), this tensor has $M \times 2^b$ elements. For 4-bit quantization, this is a **16x memory expansion** over the input size.
2. **Computational Complexity**: Finding the minimum absolute difference involves $O(n\_levels)$ operations per element, leading to $O(M \times 2^b)$ total operations.

## Proposed Optimization
Replace the centroid-based search with `torch.bucketize` using precomputed boundaries:

```python
return torch.bucketize(x, self.boundaries.to(x.device))
```

### Benefits
1. **Memory Efficiency**: `torch.bucketize` operates directly on the input and returns indices of the same shape, avoiding the $O(n\_levels)$ memory expansion. The memory complexity is reduced from $O(M \times 2^b)$ to $O(M)$.
2. **Computational Efficiency**: `torch.bucketize` uses binary search to find the correct bucket, reducing the complexity per element from $O(2^b)$ to $O(b)$. For 4-bit quantization, this is a **4x reduction** in operations ($16 \to 4$).
3. **Hardware Acceleration**: `torch.bucketize` is a highly optimized kernel in PyTorch, leveraging SIMD instructions on CPU and specialized hardware on GPU/XPU more effectively than a sequence of `unsqueeze`, `sub`, `abs`, and `argmin`.

## Measurement Disclaimer
Establishment of a live benchmark was not possible in this environment due to missing `torch` dependencies. However, the theoretical benefits of reducing memory complexity from $O(M \times 2^b)$ to $O(M)$ and computational complexity from $O(2^b)$ to $O(b)$ are well-established for this type of optimization in deep learning kernels.
